# Run and deploy

The app needs no keys, database, external datasets or GPU, and it never writes files.
See the [README](../README.md) for running it locally.

## Streamlit Community Cloud

Select this repository, choose `app.py` as the entry point and Python 3.12. The root
`requirements.txt` installs everything needed, and no secrets are required. After
launch, check both pages, a download and a comparison in the Advanced lab.

## Container

```sh
docker build -t does-wiring-matter .
docker run --rm -p 8501:8501 does-wiring-matter
```

The Dockerfile uses a non-root user and a health check. It has not been built or tested yet.
