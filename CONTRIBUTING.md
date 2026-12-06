# Contributing

Bug reports that include the command you ran, the full error and your OS, Python version and device (CPU, CUDA or Apple MPS) are the most useful thing you can send.

## Before a pull request

```sh
python -m compileall -q .
# no extra tests
```

Never commit model weights, checkpoints, datasets, caches or `.env` files. Weights live on Hugging Face. Do not add GPL, LGPL or AGPL code or dependencies. Keep pull requests small and focused.
