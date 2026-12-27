"""Load the trained native SigLIP blocks into its standard Transformers model."""
import hashlib
from pathlib import Path

from safetensors.torch import load_file

BASE_WEIGHTS="2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8"

def load_weak_model(base_directory,head_file):
    from transformers import AutoModel
    import torch
    directory=Path(base_directory)
    with (directory/"model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest()!=BASE_WEIGHTS:
            raise ValueError("Base checkpoint does not match the experiment.")
    model=AutoModel.from_pretrained(directory,local_files_only=True,torch_dtype=torch.float32,attn_implementation="sdpa")
    parts={"iv":model.vision_model.encoder.layers[-1],"inorm":model.vision_model.post_layernorm,
           "ipool":model.vision_model.head,"tv":model.text_model.encoder.layers[-1],
           "tnorm":model.text_model.final_layer_norm,"tpool":model.text_model.head}
    weights=load_file(str(head_file))
    assert set(k.split(".")[0] for k in weights)==set(parts)
    for prefix,module in parts.items():
        module.load_state_dict({k[len(prefix)+1:]:v for k,v in weights.items() if k.startswith(prefix+".")},strict=True)
    return model.eval()

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description="Export a standard Transformers checkpoint.")
    parser.add_argument("base_directory");parser.add_argument("head_file");parser.add_argument("new_directory")
    args=parser.parse_args()
    dest=Path(args.new_directory);dest.mkdir(parents=True,exist_ok=False)
    model=load_weak_model(args.base_directory,args.head_file)
    model.save_pretrained(dest)
    from transformers import AutoProcessor
    AutoProcessor.from_pretrained(args.base_directory,local_files_only=True,use_fast=False).save_pretrained(dest)
