# Boston by Sight

Search Boston's streets by what you want to see. Type "murals" or "old brick with ivy" and get real street photos on a map.

When you can see what you want but can't name it, press **More like this** under any result. You get the photos that look most like that one, and your browser's Back button returns to your search.

Pick a **neighborhood** to search only there. The number beside each one is how many of its photos you have.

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

With no photos yet, the other commands say so and show what to type next, without downloading the model.

### The whole city overnight

```powershell
sight build-all
```

This adds all 15 areas in turns: 500 photos for each, then 500 more for each, until every area is complete. However early you stop it, every area it reached has a fair share. An area's photos are picked from all over it, not from one corner.

- **It carries on.** Press Ctrl+C whenever you like and run the same command again. Finished photos are skipped, and the slow list of an area's photos is saved and used again for 30 days.
- **It looks after itself.** If the internet drops or Mapillary stops answering, it waits and tries again, for about five hours. If one area has a problem, the others go on. Only a token that doesn't work stops it at once.
- **It tells you in the morning.** The last lines show how many photos each area has, how many are still to go, and about how long those would take.
- **It can't work while the computer sleeps.** It carries on when the computer wakes up, but for a full night, set Windows to never sleep while plugged in, under Settings > System > Power.

To see the new photos, start `sight serve` again. If you use the blind test, run `sight add-model` again too.

Some areas overlap a little. A photo there belongs to just one of them, so the numbers add up.

| Command | What it does |
| --- | --- |
| `sight coverage [area ...]` | Counts the photos, the 360 photos, and the ones worth keeping |
| `sight build AREA` | Adds an area. `--size 256` downloads smaller photos, which is enough for small models |
| `sight build-all` | Adds every area, a fair share of each first. Takes `--size` too |
| `sight add-model` | Shows the same photos to a second model, for the blind test |
| `sight find WORDS` | Searches without the page |
| `sight serve` | Opens the search page |
| `sight score` | Shows how often the top 10 results are right, for both models if there are two |
| `pytest` | Runs the tests. The browser test is skipped until you run `playwright install --only-shell chromium` once |

The 15 areas, 10 in Boston, 3 in Cambridge and 2 in Somerville, are in `src/bostonbysight/areas.py`.

## Is it any good?

Search for something, then press Yes or No on each of the first 10 photos. Once all 10 are marked, `sight score` counts that search. More like this has no Yes or No, because a mark is about words. A search in one neighborhood has none either, because the score is about the top 10 from everywhere. Do this for many different searches, including ones you expect to fail.

New photos can enter the top 10 of a search you already finished. `sight score` then says how many are still to check.

## Which model is better?

A newer model, SigLIP 2, may find better photos. To test it on the photos you already have:

```powershell
pip install -e .[dev]    # once, if you set this up before the blind test existed
sight add-model
sight serve              # then open http://localhost:8000/compare
```

The first `add-model` downloads the model, about 1.5 GB, and then every photo again. You can stop it and run it again to carry on. If you built your photos with `--size 256`, use the same here, so that both models see equally sharp photos.

The blind test mixes both top 10s and doesn't say which model found what. Mark every photo Yes or No, and both scores appear. `sight score` shows both averages over the same finished searches.

- One mark counts for both models, on both pages, and your old marks count too. But a photo you marked on the normal page is one that today's model found, so for a truly blind test, start with words you haven't marked yet.
- Only photos that both models have are compared. If one can't be downloaded any more, it is left out for both, and the page says how many.
- After adding more photos with `build` or `build-all`, run `sight add-model` again.

In [Immich's tests](https://docs.immich.app/features/searching) SigLIP 2 scored 85% and today's model 78%, but not on Boston streets.

## How it works

| File | Job |
| --- | --- |
| `mapillary.py` | Asks Mapillary for photos, and for smaller boxes where there are too many |
| `city.py` | Adds every area in turns, and waits when Mapillary is away |
| `thin.py` | Keeps the newest photo for each spot and direction |
| `model.py` | Turns photos and words into vectors |
| `compare.py` | Mixes two models' results for the blind test |
| `typed.py` | Writes the next command the way you type it |
| `store.py` | Saves vectors, places, marks and the photos still to do in one SQLite file. It doesn't save the photos |
| `search.py` | Finds the photos closest to some words, or to another photo, everywhere or in one area. This is the simple baseline to beat |
| `score.py` | Measures the results |
| `server.py`, `web/` | The search page, which only your own computer can reach |

## Good to know

- It searches for places, not people. Mapillary blurs faces and license plates, and nothing here should try to identify anyone.
- It only knows what was there when the photo was taken. Check the date.
- Photos come from [Mapillary](https://www.mapillary.com) contributors under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The page credits each one. Map data is from [OpenStreetMap](https://www.openstreetmap.org/copyright).
