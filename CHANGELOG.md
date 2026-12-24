# Changes

The version number is set in `pysortgui/_version.py`. `pysortgui-cli --version` and the title
of the window show it.

## Which version made my h5 file?

From 0.5.0 on, every `.h5` and `.h5raw` file records it, as attributes of the root group:

| Attribute | Example | Meaning |
|---|---|---|
| `converter`, `converter_version` | `PySortGUI`, `0.5.0` | The program that wrote the file |
| `converted_from` | `Open Ephys` | The source. For a copy of an h5 file: the version that made the original, if recorded |

Each group in `/Spikes` also has `saved_with`, the version that last saved those spikes. In
MATLAB: `h5readatt('rec.h5', '/', 'converter_version')`.

Older files do not record a version. Tell them apart by their contents:

| Made by | How to recognise it | After a gap in the recording |
|---|---|---|
| PyEphys / SpikeSorterGL | `/Raws/TimeStamps` is missing in the `.h5raw` | **Spike and sample times are too early.** Event times are right |
| PySortGUI before 2024-09-08 (0.3.3 and earlier) | `/Raws/TimeStamps` is present, no version | Right, unless the first file in the folder was damaged: its clock was used for all spikes |
| PySortGUI 0.4.0 | The same | Right |
| PySortGUI 0.5.0 and later | `converter_version` | Right |

In one file, spikes can have different origins. `TimeDriftCorrected` in `/SpikesHeader` says for
each channel whether its times are right after a gap (`True`) or are sample positions (`False`).

## 0.5.0 (2026-12-24)

Converted samples, times and events are the same as in 0.4.0 for the recordings that were
compared. What changed are the cases below, which stopped, lost data or gave wrong values.

**You may need to change a script:** converting the same folder twice now needs `--overwrite`.

### Conversion

| Problem in 0.4.0 | Now |
|---|---|
| Converting a folder again erased the existing h5 and any sorting saved in it | It stops and keeps the file. `data convert --overwrite` replaces it on purpose. In the window, exporting a file onto itself is refused |
| Without a start time in `messages.events`, event times started at the first event, not the first sample | Samples and events share the first recorded sample as time zero |
| A folder without `settings.xml` could not be converted | It converts. Filter cutoffs are saved as 0 and channel IDs come from the channel names |
| Recordings longer than 19.9 h at 30 kHz got negative times | Times stay 64-bit when they do not fit in 32-bit |
| Opening a `.h5raw` file failed | It opens the matching `.h5` |
| Old h5 files without timestamps could not be exported | They export, with a warning that gaps cannot be recovered |
| A folder with a restarted acquisition (`100_CH1_2.continuous`, `messages_2.events`) stopped with an error, or mixed both parts on one clock | The first acquisition is converted, with a warning. Move the files of a later one to their own folder to convert it |
| Events from Open Ephys 0.6 and later were saved with a sampling rate of 0 | The rate is taken from a `.continuous` file of the same stream |
| A damaged channel file could be used as the clock for all spikes | It is never used as the clock, and a warning names it. Old Open Ephys versions produce such files when two headstages both have an `AUX1` |
| Text in the file header was run as Python code | It is read as plain values |
| Files did not say which version made them | They do, see above |
| A clean install failed because `six` was not listed | Added to `requirements.txt` |

### Automatic sorting

| Problem in 0.4.0 | Now |
|---|---|
| KlustaKwik stopped with "Permission denied" on a Mac, because the file was not marked as a program | It is marked in the repository, and again when it runs, in case an install loses the mark |
| Spikes marked invalid were sorted again and lost their mark | They are left out of the sorting and stay invalid |
| `sorting autosort --overwrite` stopped with an error | It works |
| Channels with fewer than 42 spikes stopped with an error | They are left unsorted, with a warning |

### Tests

`python -m unittest conversion_tests/openephys_conversion.py` runs 18 tests on small made-up data,
including a real KlustaKwik run. All pass on a Mac. Two real recordings, one with a gap of 7.4 s
and one from Open Ephys 0.6, were converted before and after the changes and compared. Opening a
file, converting a folder and exporting were also run through the window's own functions, without
a visible window. Linux and Windows were not tested.

### Known limits, not changed

- The zeros that Open Ephys adds to the last block of each recording segment are kept as data.
- Filtering and spike detection run straight across a gap, so a false spike at the join is possible.
- The Open Ephys "Binary" format, the default in new versions, cannot be read.
- Channel IDs count from 0 for old recordings but from 1 for Open Ephys 0.6 (`CH5` is 4 or 5). Use
  channel names to match them.

### Going back to 0.4.0

`pip install --force-reinstall --no-deps git+https://github.com/HarryWang0210/PySortGUI.git@v0.4.0`
installs the previous version. To undo 0.5.0 in the repository, revert its merge commit:
`git revert -m 1 v0.5.0`. Files made by either version can be opened by the other.

### Credits

These changes were made for Shih-Chieh Lin's lab. The code, the tests and this document were
prepared with the help of Claude, an AI assistant made by Anthropic.

## 0.4.0 (2024-09-09) and earlier

See the commit history. The tag `v0.4.0` marks the last state before 0.5.0. It includes later
changes to the documentation and the installation, up to 2026-04-01.
