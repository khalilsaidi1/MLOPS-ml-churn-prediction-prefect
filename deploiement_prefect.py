from pipeline_prefect import all_flow, train_flow
from prefect.schedules import Cron

# Deployment for the complete pipeline
all_deployment = all_flow.to_deployment(
    name="ml-pipeline-all",
    schedule=Cron("0 8 * * *", timezone="Africa/Tunis"),
)

# Deployment for model training
train_deployment = train_flow.to_deployment(
    name="ml-pipeline-train",
    schedule=Cron("0 9 * * *", timezone="Africa/Tunis"),
)


if __name__ == "__main__":
    from prefect import serve

    serve(all_deployment, train_deployment)
