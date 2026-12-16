import os

# transformers 5 would otherwise download compiled "kernels" from the Hub and run them without asking
os.environ['USE_HUB_KERNELS'] = 'NO'
