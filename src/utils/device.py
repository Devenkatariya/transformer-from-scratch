import torch
def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        print(f"[device] GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("[device] CPU mode")
    return device
DEVICE = get_device()
