"""Convert small made-up Open Ephys recordings and check the result.

Run with: python -m unittest conversion_tests/openephys_conversion.py
"""
import os
import shutil
import stat
import tempfile
import unittest

import numpy as np
import tables
from click.testing import CliRunner

from pysortgui import __version__
from pysortgui.DataStructure import openephys, pyephysv3
from pysortgui.DataStructure.datav3 import DiscreteData, SpikeSorterData
from pysortgui.DataStructure.FunctionsLib import Sorting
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


def new_header(text):
    """The same header as Open Ephys 0.6.1 writes it."""
    return (text.rstrip().replace(b'header.sampleRate = 30000;', b'30000;')
            .replace(b'0.4', b'0.6').ljust(1024))


def new_event_header(text):
    return new_header(text).rstrip().replace(b'30000;', b';').ljust(1024)


def make_new_recording(folder, block_starts, first=FIRST, suffix=''):
    """Like make_recording, with the names, headers and messages of version 0.6."""
    temp = os.path.join(folder, 'temp')
    data = make_recording(temp, block_starts, messages=False, first=first)
    for old, new, change in (
            ('100_CH1.continuous', '100_RhythmData_CH1', new_header),
            ('100_CH2.continuous', '100_RhythmData_CH2', new_header),
            ('all_channels.events', '100_RhythmData', new_event_header)):
        with open(os.path.join(temp, old), 'rb') as f:
            content = f.read()
        ext = os.path.splitext(old)[1]
        with open(os.path.join(folder, new + suffix + ext), 'wb') as f:
            f.write(change(content[:1024]) + content[1024:])
    os.replace(os.path.join(temp, 'settings.xml'),
               os.path.join(folder, f'settings{suffix}.xml'))
    with open(os.path.join(folder, f'messages{suffix}.events'), 'w') as f:
        f.write('1662627256287, Software Time (milliseconds)\n'
                f'{first}, Start Time for Board (100) - Rhythm Data @ 30000 Hz\n')
    shutil.rmtree(temp)
    return data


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

    def test_files_record_the_version(self):
        make_recording(self.folder, self.starts)
        self.convert()
        for name in (self.h5, self.h5 + 'raw'):
            self.assertEqual(pyephysv3.converterVersion(name), f'PySortGUI {__version__}')
            with tables.open_file(name) as file:
                self.assertEqual(file.root._v_attrs.converted_from, 'Open Ephys')

        data = SpikeSorterData(self.h5, 'pyephys')
        raw = data.getRaw(0, load_data=True)
        spikes = raw.extractWaveforms(-450)
        spikes.setLabel('default')
        raw.setSpike(spikes, 'default')
        data.saveAll()
        with tables.open_file(self.h5) as file:
            self.assertEqual(file.get_node_attr('/Spikes/spike000', 'saved_with'),
                             f'PySortGUI {__version__}')

        # a file from before 0.5.0 has no version, and a copy of it says so
        for name in (self.h5, self.h5 + 'raw'):
            with tables.open_file(name, 'a') as file:
                del file.root._v_attrs.converter_version
        self.assertEqual(pyephysv3.converterVersion(self.h5), '')
        copy = os.path.join(self.folder, 'copy.h5')
        SpikeSorterData(self.h5, 'pyephys').export(copy)
        with tables.open_file(copy) as file:
            self.assertEqual(file.root._v_attrs.converted_from,
                             'h5 made by an unrecorded version')

    def test_header_text_is_not_executed(self):
        make_recording(self.folder, self.starts)
        path = os.path.join(self.folder, '100_CH1.continuous')
        with open(path, 'r+b') as f:
            f.write(header('CH1', 'Continuous', '__import__("os").getpid()'))
        with self.assertRaises(ValueError):
            openephys.readOpenEphysHeader(path)

    def test_version_06_events_have_a_rate(self):
        make_new_recording(self.folder, self.starts)
        self.convert()
        self.assertEqual(self.read('/EventsHeader')['SamplingFreq'][0], 30000)
        self.assertEqual(self.read('/Events/event100/TimeStamps')[0], EVENT_AT)

    def test_restarted_acquisition(self):
        first = make_new_recording(self.folder, self.starts)
        second = make_new_recording(self.folder, self.starts[:3], first=7000, suffix='_2')
        self.assertFalse(np.array_equal(first['CH1'], second['CH1']))
        self.convert()
        np.testing.assert_array_equal(self.read('/Raws/raw000', True), first['CH1'])
        np.testing.assert_array_equal(
            self.read('/Raws/TimeStamps', True), self.true_time)

        # the later one converts from its own folder
        own = os.path.join(self.folder, 'second')
        os.makedirs(own)
        for name in os.listdir(self.folder):
            if '_2.' in name:
                shutil.move(os.path.join(self.folder, name), own)
        self.folder, self.h5 = own, os.path.join(own, 'second.h5')
        self.convert()
        np.testing.assert_array_equal(self.read('/Raws/raw000', True), second['CH1'])
        self.assertEqual(self.read('/Raws/TimeStamps', True)[0], 0)
        self.assertEqual(self.read('/Events/event100/TimeStamps')[0], EVENT_AT)

    def test_experiment_suffix(self):
        for name, suffix in (('100_CH1.continuous', ''), ('100_CH1_2.continuous', '_2'),
                             ('100_1.continuous', ''), ('100_1_3.continuous', '_3'),
                             ('all_channels.events', ''), ('messages_2.events', '_2')):
            self.assertEqual(openephys._experimentSuffix(name), suffix, name)

    def test_damaged_channel_is_not_used_as_clock(self):
        make_recording(self.folder, self.starts)
        with open(os.path.join(self.folder, '100_CH1.continuous'), 'r+b') as f:
            f.seek(1024 + 3 * 2070)
            f.write(b'x' * 2070)
        with self.assertLogs(openephys.logger, 'WARNING'):
            self.convert()
        np.testing.assert_array_equal(
            self.read('/Raws/TimeStamps', True), self.true_time)


class AutosortTest(unittest.TestCase):
    def spikes(self, folder):
        """300 spikes of three shapes; every tenth one is marked invalid (unit 5)."""
        rng = np.random.default_rng(0)
        shape = np.sin(np.linspace(0, 6, 36)) * np.array([[100], [200], [300]])
        waveforms = shape[np.arange(300) % 3] + rng.normal(0, 5, (300, 36))
        units = np.where(np.arange(300) % 10 == 0, 5, 0)
        path = os.path.join(folder, 'rec.h5')
        open(path, 'w').close()
        data = DiscreteData(filename=path, data_format='pyephys', data_type='Spikes',
                            header={'ID': 0, 'Name': 'CH1', 'SamplingFreq': 30000},
                            timestamps=np.arange(300) * 100, unit_IDs=units,
                            waveforms=waveforms)
        return data.setUnit(units, unsorted_unit_ID=0, invalid_unit_ID=5), units == 5

    def test_invalid_spikes_stay_invalid(self):
        with tempfile.TemporaryDirectory() as folder:
            spikes, invalid = self.spikes(folder)
            self.assertEqual(spikes.invalid_unit_ID, 5)
            result = spikes.autosort()
        np.testing.assert_array_equal(
            result.unit_IDs == result.invalid_unit_ID, invalid)
        self.assertGreater(len(np.unique(result.unit_IDs[~invalid])), 1)

    def test_nothing_left_to_sort(self):
        with tempfile.TemporaryDirectory() as folder:
            spikes, _ = self.spikes(folder)
            spikes = spikes.setUnit(np.full(300, 5), invalid_unit_ID=5)
            np.testing.assert_array_equal(spikes.autosort().unit_IDs, spikes.unit_IDs)

    @unittest.skipIf(os.name == 'nt', 'no execute permission on Windows')
    def test_klustakwik_can_run_after_losing_permission(self):
        path = Sorting._KlustaKwik_executable()
        mode = os.stat(path).st_mode
        self.addCleanup(os.chmod, path, mode)
        os.chmod(path, mode & ~0o111)
        self.assertTrue(os.stat(Sorting._KlustaKwik_executable()).st_mode & stat.S_IXUSR)


if __name__ == '__main__':
    unittest.main()
