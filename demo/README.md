# Demo of MSAF

This folder has a container with the page of MSAF (`msaf ui --public`) and some example songs, to host it on [Google Cloud Run](https://cloud.google.com/run). It's online at https://msaf-778830887104.us-central1.run.app

## Your songs

The songs that you add are sent to the server only to analyze them. Nobody else can open them, and they're deleted as soon as they have been analyzed. They're never saved in a permanent storage. The results are deleted when the page hasn't been used for 30 minutes. To keep them on your computer, install MSAF (`pip install msaf`) and run `msaf ui`.

## Credits of the example songs

* Shattered World, by Sargon, from the album *Mirage*. It's in the [Sargon dataset](https://github.com/urinieto/msaf-data), with its annotated sections, and it's used here with the permission of its copyright holder.
* [Dance of the Sugar Plum Fairy](https://freemusicarchive.org/music/Kevin_MacLeod/Classical_Sampler/Dance_of_the_Sugar_Plum_Fairy), by P. I. Tchaikovsky, arranged by Kevin MacLeod ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). From the [example songs of librosa](https://librosa.org/doc/latest/recordings.html), without any changes.
* [Vibe Ace](https://freemusicarchive.org/music/Kevin_MacLeod/Jazz_Sampler/Vibe_Ace), by Kevin MacLeod ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Also from librosa, without any changes.

All their results are computed when the container is built, with all the algorithms and features, so opening them doesn't use the processor of the server. To use other songs, change them in `prepare.py`.

## Hosting it

You need a Google Cloud project with billing, and the [`gcloud` command](https://cloud.google.com/sdk/docs/install). Google builds the container, so you don't need Docker. From the root of the repository:

```bash
gcloud auth login
gcloud config set project MY_PROJECT
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

# Let the default account of the project build the container (PROJECT_NUMBER is in the output of the first command)
gcloud projects describe MY_PROJECT
gcloud projects add-iam-policy-binding MY_PROJECT --role roles/run.builder --condition None \
    --member serviceAccount:PROJECT_NUMBER-compute@developer.gserviceaccount.com
# Account without any permissions, to run the page
gcloud iam service-accounts create msaf-page

# Place for the containers
gcloud artifacts repositories create msaf --repository-format docker --location us-central1

IMAGE=us-central1-docker.pkg.dev/MY_PROJECT/msaf/msaf
gcloud builds submit demo --region us-central1 --tag $IMAGE --timeout 7200
gcloud run deploy msaf --image $IMAGE --region us-central1 --allow-unauthenticated \
    --service-account msaf-page@MY_PROJECT.iam.gserviceaccount.com \
    --cpu 2 --memory 4Gi --max-instances 1 --timeout 600
```

The build takes a while, since it computes all the results of the example songs. That's why it isn't done with `gcloud run deploy --source`, which stops after 30 minutes.

It prints the address of the page. To check that it works:

```bash
python demo/check.py https://THE_ADDRESS --long
```

Run the last two `gcloud` commands again to update it. By default, it installs the code of the `main` branch: see `MSAF` in the `Dockerfile`.

* **`--max-instances 1` is needed**: the songs of the visitors are in the memory of the server, so there can only be one. It also limits the cost.
* **Cost**: with these options, the [free tier](https://cloud.google.com/run/pricing) of each month covers about 25 hours answering requests. Nothing is charged for it while nobody uses the page. The first visit after a while takes longer, since the server has to start.
* **Limit the cost**: create a budget of the project with a [spend cap](https://docs.cloud.google.com/billing/docs/how-to/budgets-spend-caps) for Cloud Run, which stops the page when it's reached.
