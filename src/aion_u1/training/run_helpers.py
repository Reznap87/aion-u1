"""Small free-GPU preflight shared by Colab training entrypoints."""
def gpu_preflight():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU available. No CPU fallback or paid resource.")
    props = torch.cuda.get_device_properties(0)
    vram_gib = props.total_memory / (1024 ** 3)
    if vram_gib < 13:
        raise RuntimeError(f"Insufficient GPU RAM: {vram_gib:.1f} GiB")
    return {"name": props.name, "memory_gib": round(vram_gib, 2)}
