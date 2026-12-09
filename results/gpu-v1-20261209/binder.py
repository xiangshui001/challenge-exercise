"""Oracle-assisted entity and structure binding over frozen SigLIP tokens."""
import torch
from torch import nn
from torch.nn import functional as F


class Binder(nn.Module):
    def __init__(self, width=768, hidden=256):
        super().__init__()
        self.hidden = hidden
        self.visual = nn.Linear(width, hidden)
        self.text = nn.Linear(width, hidden)
        self.geometry = nn.Linear(4, hidden)
        self.entity = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.LayerNorm(hidden))
        self.identity = nn.Embedding(16, hidden)
        self.roles = nn.Parameter(torch.randn(3, hidden) * 0.04)
        self.read_query = nn.Linear(2 * hidden, hidden)
        self.pointer_query = nn.Linear(hidden, hidden)
        self.pointer_key = nn.Linear(hidden, hidden)
        self.entity_key = nn.Linear(hidden, hidden)
        self.attribute_key = nn.Linear(hidden, hidden)
        self.local_update = nn.GRUCell(2 * hidden, hidden)
        self.revision = nn.GRUCell(3 * hidden, hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, patches, boxes, entities, predicate, token_mask, category, attributes, rounds, revise):
        h = self.hidden
        patches = self.visual(patches)
        centers = (torch.arange(14, device=boxes.device) + 0.5) / 14
        y, x = torch.meshgrid(centers, centers, indexing="ij")
        xy = torch.stack((x.flatten(), y.flatten()), dim=-1)
        distance = xy[None, None] - (boxes[..., :2] + boxes[..., 2:])[..., None, :] / 2
        half = (boxes[..., 2:] - boxes[..., :2]).clamp_min(1 / 14) / 2
        # Smooth ROI pooling keeps even sub-patch boxes valid.
        roi = (-0.5 * (distance / half[..., None, :]).square().sum(-1)).softmax(-1)
        local = roi.to(patches.dtype) @ patches
        emb = self.entity(torch.cat((local, self.geometry(boxes)), dim=-1))
        categories = F.normalize(self.text(category).float(), dim=-1)
        entity_logits = 16 * (F.normalize(self.entity_key(emb).float(), dim=-1) @ categories.T)
        attribute_logits = 16 * (F.normalize(self.attribute_key(emb).float(), dim=-1) @
                                 F.normalize(self.text(attributes).float(), dim=-1).T)
        token_values = self.text(predicate)
        lexical = (token_values * token_mask[..., None]).sum(-2) / token_mask.sum(-1, keepdim=True).clamp_min(1)
        s = lexical.shape[1]
        initial = lexical + self.identity.weight[:s]
        state = initial[:, :, None] + self.roles
        # First two roles take entities; the link role can also take structures.
        allowed = self.candidate_mask(entities, s)
        keys = self.pointer_key(torch.cat((emb, initial), dim=1))
        prior = self.pointer(self.norm(state), keys, allowed)
        local_read, patch_read = self.read(state, prior, emb, initial, roi, patches)
        state = self.local_update(torch.cat((local_read, patch_read), dim=-1).flatten(0, 2),
                                  state.flatten(0, 2)).reshape_as(state)
        logits = self.pointer(self.norm(state), keys, allowed)
        if revise:
            for _ in range(rounds - 1):
                structures = state.mean(dim=2) + initial
                local_read, patch_read = self.read(state, logits, emb, structures, roi, patches)
                evidence = torch.cat((local_read, patch_read, initial[:, :, None].expand_as(state)), dim=-1)
                state = self.revision(evidence.flatten(0, 2), state.flatten(0, 2)).reshape_as(state)
                keys = self.pointer_key(torch.cat((emb, state.mean(dim=2) + initial), dim=1))
                logits = self.pointer(self.norm(state), keys, allowed)
        return entity_logits, logits, attribute_logits

    @staticmethod
    def candidate_mask(entities, s):
        batch = entities.shape[0]
        device = entities.device
        links = (~torch.eye(s, device=device, dtype=torch.bool))[None, :, None]
        links = links & (torch.arange(3, device=device)[None, None, :, None] == 2)
        return torch.cat((entities[:, None, None].expand(-1, s, 3, -1),
                          links.expand(batch, -1, -1, -1)), dim=-1)

    def pointer(self, state, keys, allowed):
        query = self.pointer_query(state)
        logits = torch.einsum("bsrh,bnh->bsrn", query, keys).float() / self.hidden**0.5
        return logits.masked_fill(~allowed, -1e9)

    def read(self, state, logits, emb, structures, roi, patches):
        weights = logits.softmax(dim=-1).to(emb.dtype)
        local = torch.einsum("bsrn,bnh->bsrh", weights, torch.cat((emb, structures), dim=1))
        joint_roi = weights[:, :, :2, :emb.shape[1]].float().mean(dim=2) @ roi
        query = self.read_query(torch.cat((state, local), dim=-1))
        attention = torch.einsum("bsrh,bph->bsrp", query, patches).float() / self.hidden**0.5
        attention = (attention + (joint_roi[:, :, None] + 1 / patches.shape[1]).log()).softmax(-1)
        return local, torch.einsum("bsrp,bph->bsrh", attention.to(patches.dtype), patches)
