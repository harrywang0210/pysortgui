"""Convert small made-up Open Ephys recordings and check the result.

Run with: python -m unittest conversion_tests/openephys_conversion.py
"""
import os
import tempfile
import unittest

import numpy as np
import tables
from click.testing import CliRunner

from pysortgui.DataStructure import openephys, pyephysv3
from pysortgui.DataStructure.datav3 import SpikeSorterData
from pysortgui.plugins.cli import pysortgui_cli
from pysortgui.plugins.data_export import DataConvert

DataConvert().attach_to_cli(pysortgui_cli)

FIRST = 1_000_000  # acquisition clock at the first recorded sample
BLOCK = openephys.SAMPLES_PER_RECORD
EVENT_AT = 5 * BLOCK  # samples after the first sample


def header(channel, channel_type, bit_volts):
    text = ("header.format = 'Open Ephys Data Format'; \n"
            "header.version = 0.4; \nheader.header_bytes = 1024;\n"
            "header.description = 'made up';\n"
            "header.date_created = '1-Jan-2020 120000';\n"
            f"header.channel = '{channel}';\n"
            f"header.channelType = '{channel_type}';\n"
            "header.sampleRate = 30000;\nheader.blockLength = 1024;\n"
            f"header.bufferSize = 1024;\nheader.bitVolts = {bit_volts};\n")
    return text.encode().ljust(1024)


def make_recording(folder, block_starts, messages=True, settings=True, first=FIRST):
    """block_starts: start of each 1024-sample block, in samples after the first."""
    os.makedirs(folder)
    rng = np.random.default_rng(0)
    data = {}
    for channel in ('CH1', 'CH2'):
        records = np.zeros(len(block_starts),
                           dtype=openephys._CONTINUOUS_RECORD_DTYPE)
        records['timestamp'] = first + np.asarray(block_starts)
        records['nsamples'] = BLOCK
        records['records'] = rng.integers(-500, 500, (len(block_starts), BLOCK))
        records['marker'] = openephys.RECORD_MARKER
        with open(os.path.join(folder, f'100_{channel}.continuous'), 'wb') as f:
            f.write(header(channel, 'Continuous', 0.195))
            f.write(records.tobytes())
        data[channel] = records['records'].astype(np.int16).flatten()

    events = np.zeros(2, dtype=openephys._EVENT_RECORD_DTYPE)
    events['timestamp'] = first + EVENT_AT + np.array([0, 300])
    events['eventtype'] = 3
    events['processorid'] = 100
    events['eventid'] = [1, 0]
    with open(os.path.join(folder, 'all_channels.events'), 'wb') as f:
        f.write(header('Events', 'Event', 1))
        f.write(events.tobytes())

    if messages:
        with open(os.path.join(folder, 'messages.events'), 'w') as f:
            f.write(f'{first} Software time: 1@1Hz\n'
                    f'{first} Processor: 100 start time: {first}@30000Hz\n')
    if settings:
        with open(os.path.join(folder, 'settings.xml'), 'w') as f:
            f.write('<SETTINGS><PROCESSOR NodeId="100"><CHANNEL_INFO>'
                    '<CHANNEL name="CH1" number="0"/><CHANNEL name="CH2" number="1"/>'
                    '</CHANNEL_INFO><EDITOR LowCut="1" HighCut="7500"/>'
                    '</PROCESSOR></SETTINGS>')
    return data


class ConversionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = os.path.join(temp.name, 'rec')
        self.h5 = os.path.join(self.folder, 'rec.h5')
        # ten blocks with 5000 samples missing after the fourth
        self.starts = [i * BLOCK + (5000 if i >= 4 else 0) for i in range(10)]
        self.true_time = np.concatenate(
            [np.arange(s, s + BLOCK) for s in self.starts])

    def convert(self, **kwargs):
        SpikeSorterData(self.folder, 'openephys').export(**kwargs)

    def read(self, path, raw=False):
        with tables.open_file(self.h5 + ('raw' if raw else '')) as file:
            return file.get_node(path)[:]

    def test_samples_and_times_across_a_gap(self):
        data = make_recording(self.folder, self.starts)
        self.convert()
        np.testing.assert_array_equal(self.read('/Raws/raw000', True), data['CH1'])
        np.testing.assert_array_equal(
            self.read('/Raws/TimeStamps', True), self.true_time)
        self.assertEqual(self.read('/Events/event100/TimeStamps')[0], EVENT_AT)

    def test_detected_spikes_use_true_time(self):
        make_recording(self.folder, self.starts)
        raw = SpikeSorterData(self.folder, 'openephys').getRaw(0, load_data=True)
        spikes = raw.extractWaveforms(-450)
        self.assertGreater(len(spikes.timestamps), 0)
        self.assertGreater(spikes.timestamps.max(), 10 * BLOCK)
        self.assertTrue(np.isin(spikes.timestamps, self.true_time).all())

    def test_missing_start_time_keeps_events_aligned(self):
        make_recording(self.folder, self.starts, messages=False)
        self.convert()
        self.assertEqual(self.read('/Raws/TimeStamps', True)[0], 0)
        self.assertEqual(self.read('/Events/event100/TimeStamps')[0], EVENT_AT)

    def test_missing_settings_xml(self):
        data = make_recording(self.folder, self.starts, settings=False)
        self.convert()
        # IDs then come from the channel names
        np.testing.assert_array_equal(self.read('/Raws/raw001', True), data['CH1'])

    def test_times_beyond_int32(self):
        late = 2**31 + 5
        make_recording(self.folder, [0, late])
        self.convert()
        times = self.read('/Raws/TimeStamps', True)
        self.assertEqual(times[BLOCK], late)
        self.assertGreater(times.min(), -1)

    def test_existing_file_is_kept(self):
        make_recording(self.folder, self.starts)
        self.convert()
        with tables.open_file(self.h5, 'a') as file:
            file.create_group('/', 'Sorting')
        with self.assertRaises(FileExistsError):
            self.convert()
        with tables.open_file(self.h5) as file:
            self.assertIn('/Sorting', file.root)
        self.convert(overwrite=True)
        with tables.open_file(self.h5) as file:
            self.assertNotIn('/Sorting', file.root)

    def test_command_line_skips_converted_folder(self):
        make_recording(self.folder, self.starts)
        run = lambda *args: CliRunner().invoke(
            pysortgui_cli, ['data', 'convert', self.folder, *args]).exit_code
        self.assertEqual(run(), 0)
        self.assertEqual(run(), 1)
        self.assertEqual(run('--overwrite'), 0)

    def test_open_h5raw_and_refuse_export_onto_itself(self):
        data = make_recording(self.folder, self.starts)
        self.convert()
        loaded = SpikeSorterData(self.h5 + 'raw', 'pyephys')
        np.testing.assert_array_equal(loaded.getRaw(0, load_data=True).data,
                                      data['CH1'])
        with self.assertRaises(ValueError):
            loaded.export(self.h5, overwrite=True)
        self.assertEqual(len(self.read('/Raws/raw000', True)), len(data['CH1']))

    def test_export_old_h5_without_timestamps(self):
        make_recording(self.folder, self.starts)
        self.convert()
        with tables.open_file(self.h5 + 'raw', 'a') as file:
            file.remove_node('/Raws/TimeStamps')
        new = os.path.join(self.folder, 'copy.h5')
        SpikeSorterData(self.h5, 'pyephys').export(new)
        with tables.open_file(new + 'raw') as file:
            self.assertNotIn('/Raws/TimeStamps', file.root)
            self.assertIn('/Raws/raw000', file.root)

    def test_header_text_is_not_executed(self):
        make_recording(self.folder, self.starts)
        path = os.path.join(self.folder, '100_CH1.continuous')
        with open(path, 'r+b') as f:
            f.write(header('CH1', 'Continuous', '__import__("os").getpid()'))
        with self.assertRaises(ValueError):
            openephys.readOpenEphysHeader(path)


if __name__ == '__main__':
    unittest.main()
