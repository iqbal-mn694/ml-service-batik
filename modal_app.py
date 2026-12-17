
import modal

# Build container image
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync()
    .add_local_dir("app", remote_path="/root/app")
)

# Initialize Modal application
app = modal.App(
    "batik-demand-api",
    image=image
)

@app.function(
    memory=2048,
    scaledown_window=300,
    env={
        "APP_ENVIRONMENT": "production",
    },
)

@modal.concurrent(max_inputs=20)
@modal.asgi_app(requires_proxy_auth=False)
def fastapi_app():
    from app.main import app as web_app

    return web_app
