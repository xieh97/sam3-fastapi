# Sam3-FastAPI: SAM3 as a Service

A web service for Meta's Segment Anything Model 3 (SAM3), built with FastAPI and containerized with Docker.

## Features

- 🚀 FastAPI-powered REST API with automatic OpenAPI documentation
- 🐳 Dockerized deployment for consistent environments
- ⚡ GPU acceleration support for faster inference
- 📋 Interactive API docs at `/docs` endpoint when running
- 🔄 Stateless architecture for easy horizontal scaling

## Prerequisites

- [Docker](https://docs.docker.com/get-started/get-docker/) and Docker Compose
- NVIDIA GPU (optional, for GPU acceleration)

## Quick Start

### 1. Clone the Repository

```shell
git clone https://github.com/xieh97/sam3-fastapi.git
cd sam3-fastapi
```

### 2. Run with Docker

```shell
# Build the Docker image
docker compose build

# Start the service in detached mode
docker compose up -d

# View logs (optional)
docker compose logs -f

# Stop and remove the container
docker compose down
```

The API will be available at `http://localhost:8000`. Visit `http://localhost:8000/docs` for interactive API
documentation.

### 3. Test the API

Use the provided Jupyter notebook to verify the service is working:

```shell
jupyter notebook tutorial_sam3-fastapi.ipynb
```

## API Endpoints

| Method | Endpoint   | Description                          |
|--------|------------|--------------------------------------|
| POST   | `/predict` | Segment objects in an uploaded image |
| GET    | `/health`  | Health check endpoint                |
| GET    | `/docs`    | Interactive Swagger documentation    |

## Configuration

The service can be configured through environment variables in `docker-compose.yaml` (or `app.env`):

| Variable     | Description               | Default         |
|--------------|---------------------------|-----------------|
| `MODEL_NAME` | SAM3 model variant        | `facebook/sam3` |
| `HF_TOKEN`   | Hugging Face access token |                 |

## Contact

If you encounter any issues or have questions,
please [open an issue](https://github.com/xieh97/sam3-fastapi/issues) on this repository.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
