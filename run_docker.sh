#!/usr/bin/env bash

set -e

PORT=8000
CONTAINER_NAME="speaches"

echo "Checking if port $PORT is available..."
if lsof -Pi :$PORT -sTCP:LISTEN -t >/dev/null 2>&1; then
    echo "ERROR: Port $PORT is already in use."
    echo "Processes using port $PORT:"
    lsof -Pi :$PORT -sTCP:LISTEN
    exit 1
fi

echo "Port $PORT is available."

echo "Stopping and removing existing container if it exists..."
docker stop $CONTAINER_NAME 2>/dev/null || true
docker rm $CONTAINER_NAME 2>/dev/null || true

echo "Pulling latest CUDA image..."
docker pull ghcr.io/speaches-ai/speaches:latest-cuda

echo "Starting Speaches container with 4 GPUs..."
docker run \
    --detach \
    --name $CONTAINER_NAME \
    --gpus all \
    --restart unless-stopped \
    --publish 0.0.0.0:$PORT:8000 \
    --volume hf-hub-cache:/home/ubuntu/.cache/huggingface/hub \
    ghcr.io/speaches-ai/speaches:latest-cuda

echo ""
echo "Container started successfully!"
echo "Container ID: $(docker ps -q -f name=$CONTAINER_NAME)"
echo ""
echo "Service will be available at: http://0.0.0.0:$PORT"
echo "Health check endpoint: http://0.0.0.0:$PORT/health"
echo ""
echo "Waiting for service to be ready (this may take a minute for first-time model download)..."
echo "You can check logs with: docker logs -f $CONTAINER_NAME"
echo ""

for i in {1..60}; do
    if curl -s http://0.0.0.0:$PORT/health >/dev/null 2>&1; then
        echo "Service is ready!"
        exit 0
    fi
    echo "Waiting for service... ($i/60)"
    sleep 2
done

echo "WARNING: Service did not respond to health check within 2 minutes."
echo "Check logs with: docker logs $CONTAINER_NAME"
exit 1
