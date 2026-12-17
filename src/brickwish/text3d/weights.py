"""
Loading of the networks' weights. The `load_file` of safetensors maps the file into memory and copies it page by page, which takes
three times as long on Windows as reading it. This one gives the same tensors, bit for bit.
"""
import json
from pathlib import Path

import torch
from torch.overrides import TorchFunctionMode

_DTYPES = {'F64': torch.float64, 'F32': torch.float32, 'F16': torch.float16, 'BF16': torch.bfloat16, 'I64': torch.int64,
           'I32': torch.int32, 'I16': torch.int16, 'I8': torch.int8, 'U8': torch.uint8, 'BOOL': torch.bool}
CHUNK = 1 << 26


def fetch(repo: str, name: str) -> str:
    """Path of a file of a Hugging Face repository, downloaded at the first use. The server is not asked again after that."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    try:
        return hf_hub_download(repo, name, local_files_only=True)
    except LocalEntryNotFoundError:
        return hf_hub_download(repo, name)


class NoRandomWeights(TorchFunctionMode):
    """While a network is made whose weights are loaded right after: it need not fill them with random numbers first."""
    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func in (torch.Tensor.uniform_, torch.Tensor.normal_, torch.Tensor.erfinv_):
            return args[0]
        return func(*args, **(kwargs or {}))


def load_file(path: str | Path, device: str = 'cuda') -> dict[str, torch.Tensor]:
    """The tensors of a .safetensors file. Those of one file share their memory: it is free when all of them are gone."""
    device = torch.device(device)
    if device.type != 'cuda':
        from safetensors.torch import load_file as load
        return load(path, device=str(device))
    with open(path, 'rb', buffering=0) as file:
        header = json.loads(file.read(int.from_bytes(file.read(8), 'little')))
        header.pop('__metadata__', None)
        data = torch.empty(max(t['data_offsets'][1] for t in header.values()), dtype=torch.uint8, device=device)
        # one buffer is read into while the other one is on its way to the GPU
        buffers = [(torch.empty(CHUNK, dtype=torch.uint8, pin_memory=True), torch.cuda.Event()) for _ in range(2)]
        at, k = 0, 0
        while at < len(data):
            buffer, copied = buffers[k % 2]
            copied.synchronize()
            n = file.readinto(memoryview(buffer.numpy())[:len(data) - at])
            if not n:
                raise ValueError(f'{path} ends too early')
            data[at:at + n].copy_(buffer[:n], non_blocking=True)
            copied.record()
            at, k = at + n, k + 1
        for _, copied in buffers:
            copied.synchronize()
    out = {}
    for name, t in header.items():
        (start, end), dtype = t['data_offsets'], _DTYPES[t['dtype']]
        part = data[start:end]
        out[name] = (part if start % dtype.itemsize == 0 else part.clone()).view(dtype).reshape(t['shape'])
    return out
