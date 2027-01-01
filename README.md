# Boston by Sight

Search Boston's streets by what you want to see. Type "murals" or "old brick with ivy" and get real street photos on a map.

When you can see what you want but can't name it, press **More like this** under any result. You get the photos that look most like that one, and your browser's Back button returns to your search.

There are no tags behind it. An image model (CLIP) turns every photo into a vector, turns your words into the same kind of vector, and finds the closest photos.

**Next:** better results, then walking routes past the best matches.

## Set it up

You need Python 3.11 or newer. In PowerShell, inside this folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .[dev]
Copy-Item .env.example .env
notepad .env
```

Paste your [Mapillary token](https://www.mapillary.com/dashboard/developers) after `MAPILLARY_TOKEN=` and save. Git ignores `.env`, so the token stays on your computer.

On a Mac or Linux, use `source .venv/bin/activate` and `cp .env.example .env`.

## Use it

```powershell
sight coverage                      # how many photos each area has
sight build back-bay --limit 500    # download and process photos
sight serve                         # open the search page at http://localhost:8000
```

The first `build` also downloads the model, about 600 MB. You can stop `build` at any time and run it again to carry on.

| Command | What it does |
| --- | --- |
| `sight coverage [area ...]` | Counts the photos, the 360 photos, and the ones worth keeping |
| `sight build AREA` | Adds an area. `--size 1024` uses sharper photos and is slower |
| `sight add-model` | Shows the same photos to a second model, for the blind test |
| `sight find WORDS` | Searches without the page |
| `sight serve` | Opens the search page |
| `sight score` | Shows how often the top 10 results are right, for both models if there are two |
| `pytest` | Runs the tests. The browser test is skipped until you run `playwright install --only-shell chromium` once |

The 15 areas, 10 in Boston, 3 in Cambridge and 2 in Somerville, are in `src/bostonbysight/areas.py`.

## Is it any good?

Search for something, then press Yes or No on each of the first 10 photos. Once all 10 are marked, `sight score` counts that search. More like this has no Yes or No, because a mark is about words. Do this for many different searches, including ones you expect to fail.

## Which model is better?

A newer model, SigLIP 2, may find better photos. To test it on the photos you already have:

```powershell
pip install -e .[dev]    # once, if you set this up before the blind test existed
sight add-model
sight serve              # then open http://localhost:8000/compare
```

The first `add-model` downloads the model, about 1.5 GB, and then every photo again. You can stop it and run it again to carry on. If you built your photos with `--size 1024`, use the same here, so that both models see equally sharp photos.

The blind test mixes both top 10s and doesn't say which model found what. Mark every photo Yes or No, and both scores appear. `sight score` shows both averages over the same finished searches.

- One mark counts for both models, on both pages, and your old marks count too. But a photo you marked on the normal page is one that today's model found, so for a truly blind test, start with words you haven't marked yet.
- Only photos that both models have are compared. If one can't be downloaded any more, it is left out for both, and the page says how many.
- After adding more photos with `build`, run `sight add-model` again.

In [Immich's tests](https://docs.immich.app/features/searching) SigLIP 2 scored 85% and today's model 78%, but not on Boston streets.

## How it works

| File | Job |
| --- | --- |
| `mapillary.py` | Asks Mapillary for photos, and for smaller boxes where there are too many |
| `thin.py` | Keeps the newest photo for each spot and direction |
| `model.py` | Turns photos and words into vectors |
| `compare.py` | Mixes two models' results for the blind test |
| `store.py` | Saves vectors, places and marks in one SQLite file. It doesn't save the photos |
| `search.py` | Finds the photos closest to some words, or to another photo. This is the simple baseline to beat |
| `score.py` | Measures the results |
| `server.py`, `web/` | The search page, which only your own computer can reach |

## Good to know

- It searches for places, not people. Mapillary blurs faces and license plates, and nothing here should try to identify anyone.
- It only knows what was there when the photo was taken. Check the date.
- Photos come from [Mapillary](https://www.mapillary.com) contributors under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The page credits each one. Map data is from [OpenStreetMap](https://www.openstreetmap.org/copyright).
