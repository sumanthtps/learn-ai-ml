---
id: bits-api-s7-mlops-mlflow
title: "MLOps, its life cycle and components, MLflow and AWS SageMaker"
sidebar_label: "4 · MLOps, MLflow and SageMaker"
sidebar_position: 4
slug: /bits/api-driven-cloud-architecture/session-7/mlops-mlflow-sagemaker
description: "The session 7 deck in order, last part: MLOps and its life cycle, the seven components and the tools landscape, MLflow tracking, registry, serving and artifacts with a run you can reproduce, AWS SageMaker, and the exam notes."
tags: [bits, api, mlops, mlflow, sagemaker]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** MLOps runs the machine-learning loop as an engineered, repeatable process, MLflow records and versions every experiment and model, and SageMaker offers the same on managed AWS infrastructure.

:::tip Before you start
- [The machine-learning life cycle, metrics and SEMMA](/docs/bits/api-driven-cloud-architecture/session-7/life-cycle-metrics-semma) for the loop that MLOps standardises.
- [Release and readiness](/docs/bits/api-driven-cloud-architecture/session-6/release-and-readiness) for registries, release strategies and drift.
- Reading time about 55 minutes, plus 5 minutes for the code.
- After this chapter you can:
  - list the MLOps components and what each does;
  - log parameters, metrics and a model with MLflow, register versions, and roll back;
  - say what the files in an MLflow model folder are for;
  - tell SageMaker Canvas from Studio.
:::

:::note Source and status
- Follows the class of 12 December 2026 and the deck "Lecture 7", slide titles in deck order. MLOps was covered in the earlier webinar, so the class went through it quickly.
- The MLflow code ran with Python 3.9, mlflow 3.1.4, scikit-learn 1.6.1 and a local SQLite store. It stands in for a team server. SageMaker was not run: no AWS account was used.
- The deck's metric values (accuracy 0.785 and so on) are quoted from the deck. The code prints its own numbers.
- There was no quiz. The practice questions are written for this site.
:::

## In 30 seconds

- A data scientist trains a model on a laptop and it works. Months later nobody knows which data, settings or code made it.
- Everyday example: a lab notebook that records every experiment, so any result can be repeated.
- Analogy: MLflow is the notebook and the shelf. Tracking is the notebook. The registry is the shelf with a label on the version in use.
- Result: three runs, three registered versions, version 3 promoted and then rolled back to version 2, the best by RMSE.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| MLOps | Machine Learning Operations: running the ML loop as engineering | Automated retraining |
| Experiment | A collection of runs | "diabetes-progression" |
| Run | One execution that logs parameters and results | rf-depth-4 |
| Artifact | A file an experiment produces | model.pkl |
| Model registry | Central store of model versions and stages | diabetes-rf v2 |
| Stage transition | Moving a version from development to staging to production | v3 to production |
| Serving | Making a model reachable by other applications | A REST API |

## MLOps

- Now to MLOps, which was covered in the webinar, so the same ground is repeated here.
- **MLOps stands for Machine Learning Operations.** It is very important in this course.
- It combines machine learning, software engineering, data engineering and DevOps practices, to develop, deploy, monitor and maintain machine-learning models efficiently.
- It is a set of practices that **standardises and streamlines** the development and deployment of machine-learning models.
- It covers the **entire machine-learning workflow**: data collection, model development, training, deployment and model management.
- **Standardisation** means a common process that developers and data scientists can follow.
- **Streamlining** means simplifying and automating the repetitive processes.

## MLOps Lifecycle

- The MLOps cycle shows model development and model operations as one continuous process.

<Infographic
  src="/img/bits-api/s7-mlops-lifecycle.png"
  alt='A figure-of-eight cycle. The left loop has data prep, develop, and re-train. The right loop has deploy, inference and monitor. The crossing has EDA and review.'
  caption="Where to look: 1. the left loop is model development. 2. the right loop is model operations. 3. the crossing, EDA and review, joins them."
/>

- **EDA** is the first step. Understand the data set before training. For a data set meant to predict whether a person has diabetes, examine the variables and the relationships between them.
- **Data prep.** Convert the raw data into a format suitable for training: handle missing values, encode categorical variables, normalise.
- **Develop** the model with a suitable algorithm, such as logistic regression or random forest.
- **Train or retrain.** Train with historical data. When new data becomes available, retrain to improve performance.
- **Review.** Evaluate the trained model before deployment: recall, precision, F1 score and fairness.
- **Deploy.** Make the model available in a production environment, for example as a REST API on Azure or AWS.
- **Inference.** Give new input data to the deployed model and get a prediction.
- **Monitor.** Watch whether performance is falling or rising. It is a continuous cycle.

## MLOps Components

- There are **seven major components** in the MLOps life cycle.

<Infographic
  src="/img/bits-api/s7-mlops-components.png"
  alt='Seven boxes in two rows. Top row: exploratory data analysis, data prep and feature engineering with Delta Lake and a feature store, model training and tuning, model review and governance. Bottom row from right to left: model inference and serving, model deployment and monitoring, automated model retraining.'
  caption="Where to look: 1. the top row is the build side. 2. the red arrow turns the flow back along the bottom row. 3. automated retraining is the last box and closes the loop."
/>

1. **Exploratory data analysis.** Understand the data, which may come from different sources: a database, documents, images, audio, video. Tools: Pandas, NumPy, Matplotlib and other statistical analysis libraries.
2. **Data prep and feature engineering.** Delta Lake is for storage. A data lake can be used too. A **feature store** is a centralised system for reusing machine-learning features.
3. **Model training and tuning.** Training learns from the training data set. Tuning fine-tunes the hyper-parameters.
4. **Model review and governance.** Ensure models are properly documented and evaluated. There should be validation checks and security checks.
5. **Model inference and serving.** The actual process of generating predictions.
6. **Model deployment and monitoring.** Deploy to the production environment. Monitor the prediction quality, memory usage and response time.
7. **Automated model retraining.** When new data is available, or the performance drops below some threshold, a retraining pipeline is triggered automatically.

## MLOps Tools Landscape

- These are the tools used, by area:
  - **Model monitoring:** Arize, Evidently AI, Fiddler, Lossy-wise, Unravel.
  - **Model deployment and serving:** BentoML, Kubeflow, Seldon, TensorFlow.
  - **Feature engineering:** dotData, Feast and similar. **Model versioning:** MLflow and similar. **Experiment tracking:** TensorFlow-based tools, Comet, Neptune. **Hyper-parameter optimisation:** Scikit-Optimize and similar. **Data management:** data labelling and data storage and versioning tools.
  - **End-to-end MLOps:** Amazon SageMaker, Databricks and others.
- MLflow is an open-source machine-learning life-cycle platform. In AWS, **AWS SageMaker** does the same thing as a managed cloud ML platform.

<Infographic
  src="/img/bits-api/s7-mlops-tools-landscape.png"
  alt='A landscape of MLOps tools in boxes: operationalisation (model monitoring, model deployment and serving), modelling (feature engineering, model versioning, experiment tracking, hyper-parameter optimisation), data management (data labelling, data storage and versioning) and end-to-end MLOps.'
  caption="Where to look: 1. the top band is operations. 2. the middle band is modelling. 3. the bottom bands are data management and all-in-one platforms such as SageMaker."
/>

:::note Correction
- The recording names some tools by sound, such as "Qflow" for Kubeflow and "Loss Wise" for Lossy-wise. The list above uses the names on the figure.
:::

## MLFlow

- MLflow is an **open-source** platform for managing the machine-learning life cycle.
- It was **developed by Databricks**. It provides a suite of tools to streamline developing, deploying and monitoring machine-learning models.
- It lets you **log parameters, code versions, metrics and artifacts** for each run, so it is easier to keep track of experiments and results.
- It is a centralised platform where you can record and compare experiments.
- It is particularly useful for organisations and teams that work on multiple machine-learning projects and need collaboration, reproducibility and scalability.

## MLFlow Components

<Infographic
  src="/img/bits-api/s7-mlflow-components.png"
  alt='Eight tiles: experiment tracking, visualization, generative AI, observability, evaluation, models, model registry and serving.'
  caption="Where to look: 1. each tile is one MLflow capability. 2. the next eight sections follow these tiles in order."
/>

## Experiment Tracking

- **Purpose:** track and log the details of machine-learning experiments: model parameters, metrics, artifacts and source-code versions.
- **Features:** a user-friendly interface to view and compare experiments, which makes results easier to reproduce and the progress of different models easier to manage over time.
- An **experiment** is a collection of machine-learning runs. A **run** is one individual execution.
- Take a random forest. Train it, and track the hyper-parameters (the number of trees, the depth), the accuracy, the precision, the recall and the source code.

## Visualization

- **Purpose:** tools to visualise the metrics and outputs of experiments, such as accuracy and performance metrics.
- **Features:** create interactive plots to analyse and compare results across runs. That helps identify trends, anomalies and the best-performing models.
- Suppose you trained five models: SVM, naive Bayes, random forest, ANN and KNN. The visualisation helps you understand the results in a GUI.

## Generative AI

- **Purpose:** features specific to generative AI models, such as managing experiments on text generation, image synthesis or other generative tasks.
- **Features:** it could include tracking, evaluating and optimising generative models. This depends on the MLflow version or plugins in use, and on the integrations used.
- Example, a later lab: a **customer-support chatbot**. You are developing a chatbot and want to try different prompts and model configurations.
  - **Temperature** is a setting that influences the randomness of the generated response.
  - MLflow records the temperature, the relevance score and the response time.
  - A user gives a prompt, it goes to the generative model, it generates a response, and the response is evaluated.

## Observability

- **Purpose:** insight into the operational side of models: performance, drift and data changes over time.
- **Features:** track models in production and make sure they keep performing as expected. It might include alerts for model degradation or unexpected behaviour.
- Observability means having enough information about the model to understand its behaviour and diagnose problems.
- Take a fraud-detection model trained on historical data. Fraudsters change their behaviour, so the model may not be effective with new data.
  - Consider **data drift**.
  - Consider **concept drift**: the relationship between the input and the target changes.
- MLflow gives observability capabilities. For **continuous production drift monitoring** you may need more infrastructure.

## Evaluation

- **Purpose:** tools to evaluate model performance on different metrics.
- **Features:** automate evaluating models against specific criteria or data sets, for a consistent method of judging quality and suitability for deployment.
- Systematically measure performance: MAE, RMSE and R-squared for regression, and accuracy, precision and recall for classification.
- Organisations can define **minimum acceptance criteria**, threshold values that a model must meet.

## Models

- **Purpose:** a central place to manage different versions of models.
- **Features:** a model repository where users register and store trained models, manage versions and track deployment status. It enables collaboration by sharing model artifacts and versions.
- After training, the model exists in the computer's memory. For a random forest trained in Python, if the process ends without saving, the trained model is lost. So it must be saved as an **artifact**.
- An **MLflow Model** is a standard way of packaging a trained model with the information needed to load and use it: the model weights, the metadata, and the software dependencies.
- MLflow supports models from different frameworks: scikit-learn, TensorFlow, PyTorch, XGBoost and others.

## Model Registry

- **Purpose:** a collaborative platform to manage the full life cycle of machine-learning models, from development to deployment.
- **Features:** model versioning, stage transitions (such as staging to production), annotations and approval processes. It ensures a controlled and organised way to handle model versions.
- The registry is a **centralised repository** to register, organise, version and manage trained models.
  - A prediction model may have four versions. The registry holds the information about all of them.
  - **Stage transition:** the model goes to a development environment, then to staging where it is tested and validated, and then it is made live in production.
  - **Rollback:** if version 3 is deployed to production and generates wrong predictions, roll back to the previous version.
  - **Model lineage:** the origin and the development history of the model, so you have its complete history.

<Infographic
  src="/img/bits-api/s7-mlflow-registry.png"
  alt='Three version boxes of the registered model diabetes-rf. Version 1 from run rf-depth-2 with RMSE 61.033. Version 2 from run rf-depth-4 with RMSE 60.783, the best. Version 3 from run rf-depth-8 with RMSE 61.900. A red arrow shows the production alias moved to version 3, then a green arrow shows it rolled back to version 2.'
  caption="Where to look: 1. each box is a registered version with its run and error. 2. the red arrow is the promotion. 3. the green arrow is the rollback to the best version."
/>

## Serving

- **Purpose:** make it easy to deploy machine-learning models to production environments. A served model is one that other applications can access.
- **Features:** tools to deploy a model as a **REST API**, or to integrate it into existing applications or microservices. It supports real-time predictions and scalability, helps to automate deployment, and keeps models easy to use.

## Metrics Summary

- These are metrics that MLflow shows for a run. The deck's example:
  - **Accuracy 0.785:** the model correctly predicted about 78.5% of the instances.
  - **CPU usage 11.3%:** the model used 11.3% of the CPU's processing capacity during execution.
  - **Memory usage 85.8%:** the model used 85.8% of the system's memory during execution.
  - **Model training time 0.09 seconds:** the model took about 0.09 seconds to train.

## MLFlow - Artifacts

- Artifacts are the outputs generated by the experiments. The files of a logged model:
  - **MLmodel.** Defines the model's metadata and structure: the model type, the dependencies and the entry points for loading and running it. It is a YAML file.
  - **conda.yaml.** The Conda environment: all dependencies and their versions, to recreate the environment that runs the model. It names the Python, scikit-learn and pandas versions.
  - **model.pkl.** The serialised (pickled) trained model. Once a Python model is trained and serialised, it becomes a pickle file. It can be loaded and used for predictions without retraining.
  - **python_env.yaml.** The Python environment: the Python version and the pip dependencies, so the model runs the same way in different setups.
  - **requirements.txt.** The Python packages required, as an alternative to conda.yaml for pip-based environments.
- **pip** is a package manager only for Python. Use it if the project is Python-only and has no dependencies on other languages.
- **conda** is a multi-language package manager. It resolves dependencies across languages.

## Types of System Metrics in MLFlow

- MLflow can record system metrics during a run. The deck lists:
  - `cpu_utilization_percentage`
  - `system_memory_usage_megabytes` and `system_memory_usage_percentage`
  - `gpu_utilization_percentage`, `gpu_memory_usage_megabytes`, `gpu_memory_usage_percentage`
  - `gpu_power_usage_watts` and `gpu_power_usage_percentage`
  - `network_receive_megabytes` and `network_transmit_megabytes`
  - `disk_usage_megabytes` and `disk_available_megabytes`

### A run you can reproduce

The code logs three random-forest runs in one experiment, registers each as a version of `diabetes-rf`, promotes version 3 with an alias, rolls the alias back to version 2, loads the model by alias and inspects the saved model folder.

```python
import os
import tempfile

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

work = tempfile.mkdtemp()
mlflow.set_tracking_uri("sqlite:///" + os.path.join(work, "mlflow.db"))
exp_id = mlflow.create_experiment("diabetes-progression", artifact_location=os.path.join(work, "artifacts"))
X, y = load_diabetes(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)

for depth in (2, 4, 8):
    with mlflow.start_run(experiment_id=exp_id, run_name=f"rf-depth-{depth}"):
        model = RandomForestRegressor(n_estimators=50, max_depth=depth, random_state=0).fit(X_tr, y_tr)
        pred = model.predict(X_te)
        mlflow.log_param("max_depth", depth)
        mlflow.log_param("n_estimators", 50)
        mlflow.log_metric("mae", mean_absolute_error(y_te, pred))
        mlflow.log_metric("rmse", mean_squared_error(y_te, pred) ** 0.5)
        mlflow.log_metric("r2", r2_score(y_te, pred))
        mlflow.sklearn.log_model(model, name="model", input_example=X_te[:2], registered_model_name="diabetes-rf")

client = MlflowClient()
runs = mlflow.search_runs(experiment_ids=[exp_id], order_by=["metrics.rmse ASC"])
print(runs[["tags.mlflow.runName", "params.max_depth", "metrics.mae", "metrics.rmse", "metrics.r2"]].round(3).to_string(index=False))
print("best run:", runs.iloc[0]["tags.mlflow.runName"])
for mv in sorted(client.search_model_versions("name='diabetes-rf'"), key=lambda v: int(v.version)):
    print("registry version", mv.version, "from run", client.get_run(mv.run_id).info.run_name)

client.set_registered_model_alias("diabetes-rf", "production", 3)
print("production alias ->", client.get_model_version_by_alias("diabetes-rf", "production").version)
client.set_registered_model_alias("diabetes-rf", "production", 2)
print("after rollback    ->", client.get_model_version_by_alias("diabetes-rf", "production").version)
loaded = mlflow.sklearn.load_model("models:/diabetes-rf@production")
print("loaded model predicts", loaded.predict(X_te[:3]).round(1).tolist())

path = mlflow.artifacts.download_artifacts(run_id=runs.iloc[0]["run_id"], artifact_path="model", dst_path=os.path.join(work, "dl"))
print("model folder:", sorted(os.listdir(path)))
for line in open(os.path.join(path, "MLmodel")).read().splitlines():
    if line.strip().startswith(("python_version", "sklearn_version", "loader_module", "model_type")):
        print(" ", line.strip())
```

Output:

```text
tags.mlflow.runName params.max_depth  metrics.mae  metrics.rmse  metrics.r2
         rf-depth-4                4       47.806        60.783       0.256
         rf-depth-2                2       49.137        61.033       0.250
         rf-depth-8                8       48.713        61.900       0.228
best run: rf-depth-4
registry version 1 from run rf-depth-2
registry version 2 from run rf-depth-4
registry version 3 from run rf-depth-8
production alias -> 3
after rollback    -> 2
loaded model predicts [252.3, 250.3, 177.4]
model folder: ['MLmodel', 'conda.yaml', 'input_example.json', 'model.pkl', 'python_env.yaml', 'registered_model_meta', 'requirements.txt', 'serving_input_example.json']
  loader_module: mlflow.sklearn
  python_version: 3.9.6
  sklearn_version: 1.6.1
```

**Reading the output.**

- The table is the experiment view, sorted by RMSE: `rf-depth-4` is best at 60.783, with MAE 47.806 and R-squared 0.256.
- Depth 8 is worse than depth 4 (61.900 against 60.783). A deeper forest may be fitting noise, the variance side of chapter 1, though the run did not test that.
- The registry gives each run a version number. The alias `production` moves to 3 and back to 2, which is a rollback with no retraining.
- The model folder has the files of the deck's artifact list, plus `input_example.json`, `serving_input_example.json` and `registered_model_meta` that this MLflow version adds.
- The R-squared of 0.256 is low. This is a demonstration of tracking, not a good diabetes model.
- Not tested: MLflow system metrics, serving over REST, and a shared server.

**Line by line.**

- `create_experiment(..., artifact_location=...)` keeps the files in a temporary folder.
- `registered_model_name="diabetes-rf"` registers each logged model as a new version of the same registered model.
- `set_registered_model_alias(..., "production", 3)` points the name `production` at a version. Loading `models:/diabetes-rf@production` always gets the version the alias points to.

:::note Added for this site
- MLflow 3 uses **aliases** in place of the older fixed stages. The class describes the stage idea, development to staging to production. An alias such as `production` or `staging` plays that role.
:::

## SageMaker

- SageMaker is a **managed AWS platform**. It provides tools to develop, train, evaluate, deploy and manage machine-learning models.
- Its MLOps workflow gives **templates** that generate code repositories and infrastructure. You do not configure every component by hand, and you begin from a standardised project structure.
- As a developer you can track and compare machine-learning experiments. The phases are the same as before: model training, with compute infrastructure that AWS manages, then a model registry that manages versions and model metadata, then model review and governance (whether the model meets the criteria), deployment and finally monitoring.

## Sagemaker Canvas vs Studio

- **SageMaker Canvas** is a **low-code or no-code** visual interface. You build, train and deploy models without extensive programming or machine-learning expertise. You drag and drop components to define the data flow and the training.
- **SageMaker Studio** is an **integrated development environment (IDE)** for machine learning. It is a full-featured environment for data scientists and machine-learning engineers to build, train, tune, deploy and monitor models at scale. It has Jupyter notebooks, custom model training, model debugging and automated model tuning.

## Sagemaker

:::note From the slides, not explained in class
- This slide was not read out in the class. It is on the deck.
:::

- **Data Wrangler** prepares data.
- The data set is the **Pima Indian Diabetes** data set. The model is an **AutoML** model created by SageMaker. AutoML systems automatically find, select and optimise the best machine-learning model for a data set using sophisticated methods.
- Model building: select the data set, build, analyse, predict, deploy. It deploys to an **endpoint**, from which predictions can be made.
- The **SageMaker Model Registry** catalogues and manages the different model versions.

## Announcements and exam notes

- **Model paper.** A model paper will be shared within a day or so, in an announcement.
- **Syllabus.** The coming exam covers contact sessions 1 to 8. The class first said "till today" and then corrected it: it is still contact session 1 to 8, and the next one will be contact sessions 1 to 16.
- **Question style.** For both EC-2 and EC-3 the questions will be **scenario based**. A sample will be posted, and the exam will be similar.
- **Marks.** This is a 5-credit course. EC-1 is 35 marks, EC-2 is 30 and EC-3 is 35. That is different from other courses.
- **Assignment.** Assignment 2 has a **situated learning** component, after EC-2, to be explained later.
- **Submission.** Each member uploads the same submission individually, which makes it easy for the evaluator. Most submissions were on time. A late submission loses a mark, as the announcement says, though a one-day concession may be asked for. After mid-semester, scores must be submitted well before the deadline, so more than that cannot be allowed.
- **Reminder.** A few members had not submitted when the recording was made. Please upload within the time. Individual submission was clarified after a mistaken earlier note.
- **Next class.** The next session continues from here to API-driven pipelines: development and training, deployment, monitoring and scalability, as the deck's agenda lists.

## Common mistakes

- **Saving only the model file.** Without `conda.yaml`, `python_env.yaml` and `requirements.txt` it may not load elsewhere. MLflow saves them all.
- **Promoting the newest version.** Version 3 was not the best in the run above. Promote by evidence, and keep the rollback ready.
- **Treating MLflow observability as full drift monitoring.** The class says continuous production drift monitoring needs more infrastructure.
- **Doing MLOps once.** It is a loop. Without monitoring and retraining the model decays.

## Practice questions

:::note Added for this site
- The recording had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> What is the difference between an experiment and a run in MLflow?</summary>

- A run is one execution that logs parameters, metrics and artifacts. An experiment is a collection of runs.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Name the five files in an MLflow model folder from the deck and what each is for.</summary>

- MLmodel: metadata and entry points. conda.yaml: the Conda environment. model.pkl: the serialised model. python_env.yaml: the Python and pip environment. requirements.txt: the pip package list.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Name the seven MLOps components.</summary>

- Exploratory data analysis, data prep and feature engineering, model training and tuning, model review and governance, model inference and serving, model deployment and monitoring, automated model retraining.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Version 3 is in production and gives wrong predictions. What do you do in a registry?</summary>

- Roll back: point the production stage or alias to the previous good version. No retraining is needed. Use the lineage to find what changed in version 3.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> When would you use SageMaker Canvas and when Studio?</summary>

- Canvas for people without much machine-learning or programming expertise, with a drag-and-drop interface. Studio for data scientists who need notebooks, custom training, debugging and tuning.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Case study: a retail bank's fraud model was accurate at launch and is slipping. Design the MLOps loop that handles it.</summary>

- Monitor for data drift and concept drift, and for model degradation, with alerts at a threshold.
- When the threshold is crossed, trigger the automated retraining pipeline, evaluate against the acceptance criteria, register a new version, promote it through staging to production, and keep the previous version for rollback.

</details>

## Go deeper

- The MLflow documentation lists the system metrics and the model format. It was not opened for these notes; the behaviour above is from the run in this chapter.
- Databricks' MLOps glossary is the source of the deck's life-cycle figures.

## Check yourself

- I can list the MLOps components and what each does.
- I can log a run, register versions, promote and roll back.
- I can say what each MLflow model file is for.
- I can tell SageMaker Canvas from Studio.

## Where to go next

- Next: [Session 7 revision sheet](/docs/bits/api-driven-cloud-architecture/session-7/cheatsheet).
- Related: [Release and readiness](/docs/bits/api-driven-cloud-architecture/session-6/release-and-readiness) for release strategies and drift.
