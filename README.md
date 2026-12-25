# isaacs-simple-media-studio

A self-hosted tool for cutting out and reframing a subject in videos, images and GIFs. Click the subject and
[SAM 2](https://github.com/facebookresearch/sam2) finds and follows it.

> [!WARNING]
> This project was heavily created with AI. It is a personal tool, shared as is.

## Features

- Darken or remove the background, with transparent PNG, WebP and GIF export
- Crop that follows the subject, for vertical, square or custom sizes
- Automatic scene cuts, manual keyframes and simple mask shapes
- Opens most video formats, PNG, JPEG, WebP and GIF
- *Fast* mode for quicker tracking, and a button to free the graphics memory

## Requirements

- An NVIDIA graphics card (made on a GTX 1660 Super with 6 GB)
- At least one SAM 2.1 model, saved in a folder named `checkpoints` here:
  [tiny](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt) (fastest),
  [small](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt) or
  [base+](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt)

## Run with Docker

Copy the example [docker-compose.yml](docker-compose.yml), or paste it into a tool such as Dockge. Docker needs
[access to the GPU](https://docs.docker.com/compose/how-tos/gpu-support/).

```sh
docker compose up -d
```

To use it from other computers, add a `.env` file with the server's address:

```sh
STUDIO_LISTEN=0.0.0.0
STUDIO_HOSTS=192.168.1.50
```

There is no login, so only do this on a network you trust.

## Run without Docker

Needs Python 3.12 or newer and [FFmpeg](https://ffmpeg.org/download.html).

```sh
python -m venv venv
venv\Scripts\activate          # Linux: source venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip install --no-build-isolation https://github.com/facebookresearch/sam2/archive/2b90b9f5ceec907a1c18123530e92e794ad901a4.tar.gz
python start.py
```

Then open http://localhost:8420.

## Settings

Optional environment variables. With Docker, put them in a `.env` file.

| Variable | Meaning | Default |
| --- | --- | --- |
| `STUDIO_PORT` | Port | `8420` |
| `STUDIO_HOSTS` | Extra addresses the page can be opened with, separated by commas | none |
| `STUDIO_LISTEN` | Address to listen on (Docker) | `127.0.0.1` |
| `STUDIO_MODELS` | Models folder (Docker) | `./checkpoints` |
| `STUDIO_CHECKPOINTS` | Models folder (without Docker) | `./checkpoints` |
| `STUDIO_UNLOAD_MINUTES` | Minutes without use before the model leaves the graphics card (`0` = never) | `2` |
| `STUDIO_PRECISION` | `16` or `32` bit maths, if the automatic choice is slow on your card | `auto` |
| `STUDIO_BIND` | Address to listen on (without Docker) | `127.0.0.1` |
| `STUDIO_DATA` | Projects folder (without Docker) | `./data` |

## License

[MIT](LICENSE). SAM 2 and its models are by Meta, under Apache 2.0.
