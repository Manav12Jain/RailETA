# Local deployment

## Run directly on Windows

Complete the [README setup](../README.md#rebuild-from-the-source-archive) through evaluation. Double-click **Start RailETA.cmd** inside the project. It checks for the replay data and saved models, then runs `.venv\Scripts\python.exe`. Leave the window open while using the app. Stop it with Ctrl+C. For an optional API, run `.\.venv\Scripts\python.exe -m raileta serve` from the project root in a separate terminal.

## Run both services with Docker Compose

Start Docker Desktop with Linux containers. Use the [README setup](../README.md#rebuild-from-the-source-archive) through evaluation to create the files that Compose mounts. Stop any native RailETA servers to release the ports. Both services share the same image, so build it once from the repository root.

```sh
docker compose config --quiet
docker compose build dashboard
docker compose up -d --no-build --wait --wait-timeout 240
docker compose ps
```

Both services should show `healthy`. Open the [dashboard](http://127.0.0.1:8501) and [interactive API docs](http://127.0.0.1:8000/docs). The [dashboard health check](http://127.0.0.1:8501/_stcore/health) and [API health check](http://127.0.0.1:8000/health) test connectivity. Use `POST /predict` to check a forecast with the mounted files. Only the local computer can reach the published ports.

Use `docker compose logs --tail 50` to diagnose startup problems. Run `docker compose down` to stop the services and release their ports before switching back to the Windows launcher. The local model and data files stay in place.

The image contains application code and dependencies. Local model files, processed tables and evaluation results are read-only mounts. The build context excludes the raw archive and derived datasets. Rebuild the shared image after changing the application or its dependencies.

## Hosting boundary

No public deployment is configured. The dashboard imports the same inference code as the API. A future hosted build can use the point and quantile text models, metadata, grouped calibration residuals, metrics JSON and a small subset of complete test runs with their stop features. Verify permission to share any derived sample and provide attribution before publication. Keep the full dataset local. Check [Streamlit's resource guidance](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app#resource-limits) at deployment time.
