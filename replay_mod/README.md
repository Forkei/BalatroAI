# Replay Viewer for Balatro

A [Steamodded](https://github.com/Steamodded/smods) mod that records the runs you play and plays recorded runs back
inside the game.

## Install

1. You need Balatro (Steam, version 1.0.1o) with **Steamodded** and the **lovely** injector installed (follow their
   instructions).
2. Download [BalatroReplay_0.3.0.zip](https://github.com/Forkei/BalatroAI/releases/download/replay-mod-0.3.0/BalatroReplay_0.3.0.zip)
   and unzip it into `%AppData%\Balatro\Mods\` (type that into the Explorer address bar). You should end up with
   `...\Mods\BalatroReplay\main.lua`. If you had an older version, delete its folder first.
3. Start the game. The main menu shows `Replays: F8` in the lower left corner, and the **Mods** list has
   *Replay Viewer*.

## Using it

**Recording** is on by default. Play as usual; when a run ends, or you leave it, it is saved. A run you leave through the
main menu is marked "abandoned", a defeat "lost", and a run where you beat the ante 8 boss "won". A run with no moves is
not kept. To switch recording off: **Mods > Replay Viewer > Config**.

**Watching**: on the main menu press **F8**, choose a run with Up / Down and press **Enter** (or double click it).

| Key / mouse | What it does |
| --- | --- |
| Space | pause / play (starts again at the end) |
| Right / Left | one move forward / back |
| Up / Down | faster / slower (x0.5 to x16) |
| `.` or `]`  /  `,` or `[` | next / previous key moment |
| click or drag on the timeline | jump to that move |
| Home / End | start / end of the run |
| H | hide / show the overlay |
| K | hide / show the key help |
| Esc | back to the replay list |

While a replay plays the game is view only. When paused you can open the deck view and Run Info, and hover cards to read
them. If the position gets changed anyway, the viewer puts it back before the next move.

In the replay list: **E** exports the replay, **S** sorts by date, ante or best hand, **O** opens the replay folder,
**Delete** (press twice) removes a replay, Esc closes.

## Sharing a replay

**Send one**: press **F8**, choose the run, press **E**. You get one zip with a readable name in your Downloads folder, under
10 MB so it fits in a Discord message. Very long runs keep fewer saved positions to fit.

**Watch one**: drop the zip on the game window, then press **Enter**. Zips in your Downloads folder also show up in the list.

A replay from somebody else is only read as data. It cannot run code or write outside the replay folder.

## Send me your runs

I am building a Balatro bot and would like to learn from real players' runs.

1. In the game press **F8**, choose the run and press **E**. The zip is in your Downloads folder.
2. Open a new issue with the **Send a run** form on this repository and drag the zip into it (25 MB limit per file).

**The issue is public**: anyone can see it and download the zip, under your GitHub name. The two boxes in the form
(training, and a public dataset with no name on it) are separate, and both are optional.

What is in the zip:

* every move of the run, in words and as data, with money, scores and a check value per move;
* the game's own save data at the start of blinds, at shops and every few moves: deck, hand, jokers, shop, statistics of
  this run and the random number state;
* the seed, deck, stake, result, and the date and time you played (your local clock; the zip also keeps file times);
* the game, Steamodded and mod versions, **including the names of all the mods you have enabled**;
* your profile's slot number, which jokers and vouchers you have not unlocked, and whether the few cards that some tags
  depend on are discovered.

The mod does not write your profile name, Steam name or ID, Windows user name, file paths or hardware details. This was checked
on a recording from a game with no other content mods; other mods can add their own data to the save files.

Use version 0.2.0 or newer to watch runs from other people: older versions could run code hidden in a replay.

## How it keeps a replay exact

A replay is not a video. It stores what was done and does it again through the game's own functions on the same seed.
After every move the viewer compares a short code of the position with the recorded one. It repairs small differences in
place (the order of two otherwise equal cards, a seal in a standard pack, a score one chip off on very big hands). For
anything else it loads the nearest saved position from `snaps` and shows "resynced".

## Known limits

* **Same game, same mods.** A replay is only exact on the game version and mods it was recorded with. Mods that add
  jokers, decks or cards change the shops.
* **Replays with few snapshots** (older ones with snapshots only at blind starts) can jump several moves forward when
  something differs.
* **Your unlocks** are set in memory to those of the recording while it plays, and put back afterwards. Save requests are
  dropped during the replay. On leaving, the game writes its profile and settings files as usual.
* **Runs from Continue, and challenge runs**, are recorded from where you picked them up.
* Only runs started after the mod is installed are recorded. If the game crashes, the run is kept up to its last write
  (every blind and shop).
* Moves made by another mod or script from inside the game's event queue are not recorded.
* **Timing**, measured on one PC: about 5 s from F8 to a ready replay, 0.5 to 2 s to step back or jump (up to about 9 s on
  a busy PC), and about 1.3 to 1.8 moves per second at x16. Very slow computers may not keep up with x16.
* Right after leaving a replay, a new one is refused for a moment ("the game is still changing screens"): without this the
  game can crash.
* The controls need a keyboard; game pad action buttons are blocked during a replay. Esc leaves the replay even with a
  game menu open.
* Not tested: physical mouse feel while dragging the timeline, key repeat, the window losing focus.
* It will not start a replay while balatrobot's replay viewer is running.
* No video export and no editing.

## What is in the mod

Only Lua code written for this mod: no art, sound, fonts or game files. The folder `dev` holds tests and is not needed to
play. If the file `BalatroReplays/_debug` exists, the mod also writes its state to `BalatroReplays/_state.json` for
automated tests; otherwise it does not.

Balatro is made by LocalThunk and published by Playstack. This mod is unofficial and not affiliated with them.

## Developers: tests

They run without the game window. Most need your own copy of the game's Lua source
(see the root README) and recorded runs: `dev/run_all_tests.sh REPLAYS_DIR`.

## License

MIT, see `LICENSE`.
