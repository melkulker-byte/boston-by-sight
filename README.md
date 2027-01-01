# Boston by Sight

Search Boston's streets by what you want to see. Type "murals" or "old brick with ivy" and get real street photos on a map.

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

The first `build` also downloads the model, about 10 GB. You need a computer with a good graphics chip and plenty of memory (it was set up on a Mac with 32 GB). For a small, fast model, put `--model ViT-B-32/laion2b_s34b_b79k` right after `sight`, every time. Each model keeps its own data file.

You can stop `build` at any time and run it again to carry on.

| Command | What it does |
| --- | --- |
| `sight coverage [area ...]` | Counts the photos, the 360 photos, and the ones worth keeping |
| `sight build AREA` | Adds an area. `--size 256` downloads smaller photos, which is enough for small models |
| `sight find WORDS` | Searches without the page |
| `sight serve` | Opens the search page |
| `sight score` | Shows how often the top 10 results are right |
| `pytest` | Runs the tests |

The 15 areas, 10 in Boston, 3 in Cambridge and 2 in Somerville, are in `src/bostonbysight/areas.py`.

## Is it any good?

Search for something, then press Yes or No on each of the first 10 photos. Once all 10 are marked, `sight score` counts that search. Do this for many different searches, including ones you expect to fail.

## How it works

| File | Job |
| --- | --- |
| `mapillary.py` | Asks Mapillary for photos, and for smaller boxes where there are too many |
| `thin.py` | Keeps the newest photo for each spot and direction |
| `model.py` | Turns photos and words into vectors |
| `store.py` | Saves vectors, places and marks in one SQLite file. It doesn't save the photos |
| `search.py` | Finds the closest photos. This is the simple baseline to beat |
| `score.py` | Measures the results |
| `server.py`, `web/` | The search page, which only your own computer can reach |

## Good to know

- It searches for places, not people. Mapillary blurs faces and license plates, and nothing here should try to identify anyone.
- It only knows what was there when the photo was taken. Check the date.
- Photos come from [Mapillary](https://www.mapillary.com) contributors under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The page credits each one. Map data is from [OpenStreetMap](https://www.openstreetmap.org/copyright).
