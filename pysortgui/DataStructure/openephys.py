import ast
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from xml.etree import cElementTree as ET

import numpy as np
import pandas as pd

from pysortgui.DataStructure.DataClasses import DataClass, convert_and_enforce_types
from pysortgui.DataStructure.header_class import EventsHeader, FileHeader, RawsHeader, SpikesHeader

# from pydantic import BaseModel, field_validator


# common Entries
_FILE_EXTENSIONS = [
    '.spikes',
    '.continuous',
    '.events',
    '.xml',
]

# settings.xml, messages.events, and settings_2.xml, messages_2.events, ...
_NON_DATA_FILES = re.compile(r'(settings(_\d+)?\.xml|messages(_\d+)?\.events)$')

# __all__ = ['read_header']

logger = logging.getLogger(__name__)
# logger.setLevel('WARNING')
# __updated__ = '2017-05-24'

# constants
NUM_HEADER_BYTES = 1024
SAMPLES_PER_RECORD = 1024
# BYTES_PER_SAMPLE = 2
# RECORD_SIZE = 4 + 8 + SAMPLES_PER_RECORD * BYTES_PER_SAMPLE + \
#     10  # size of each continuous record in bytes
RECORD_MARKER = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 255])

# constants for pre-allocating matrices:
MAX_NUMBER_OF_SPIKES = int(1e6)
MAX_NUMBER_OF_RECORDS = int(1e6)
MAX_NUMBER_OF_EVENTS = int(1e6)

_CONTINUOUS_RECORD_DTYPE = np.dtype([
    ('timestamp', np.int64),
    ('nsamples', np.uint16),
    ('rnumber', np.uint16),
    ('records', ('>i2', SAMPLES_PER_RECORD)),
    ('marker', (np.uint8, 10)),
])

_EVENT_RECORD_DTYPE = np.dtype([
    ('timestamp', np.int64),
    ('position', np.int16),
    ('eventtype', np.uint8),
    ('processorid', np.uint8),
    ('eventid', np.uint8),
    ('channel', np.uint8),
    ('recnumber', np.uint16),
])

_SPIKE_RECORD_DTYPE = np.dtype([
    ('eventtype', np.uint8),
    ('timestamp', np.int64),
    ('softwaretimestamp', np.int64),
    ('sourceid', np.uint16),
    ('numchannels', np.uint16),
    ('numsample', np.uint16),
    ('sortedid', np.uint16),
    ('electrodeid', np.uint16),
    ('triggerchannel', np.uint16),
    ('color', (np.uint8, 3)),
    ('pcaproj', (np.float32, 2)),
])


def _parse_date_created(value):
    return datetime.strptime(value, "%d-%b-%Y %H%M%S")


@convert_and_enforce_types()
@dataclass
class OpenEphysHeader(DataClass):
    format: str  # 'Open Ephys Data Format'

    version: float  # 0.4

    header_bytes: int  # 1024

    description: str  # '(String describing the header)'

    date_created: str  # 'dd-mm-yyyy hhmmss'

    channel: str  # '(String with channel name)'

    channelType: str  # '(String describing the channel type)'

    sampleRate: int = 0  # (integer sampling rate)

    blockLength: int = 0  # 1024

    bufferSize: int = 0  # 1024

    # (floating point value of microvolts/bit for headstage channels, or volts/bit for ADC channels)
    bitVolts: int | float = 0

    # extend infomation from setting.xml
    lowCut: int | float = 0
    highCut: int | float = 0
    ID: int = 0


# class OpenEphysHeader(BaseModel):
#     format: str  # 'Open Ephys Data Format'

#     version: float  # 0.4

#     header_bytes: int  # 1024

#     description: str  # '(String describing the header)'

#     date_created: datetime  # 'dd-mm-yyyy hhmmss'

#     channel: str  # '(String with channel name)'

#     channelType: str  # '(String describing the channel type)'

#     sampleRate: int  # (integer sampling rate)

#     blockLength: int  # 1024

#     bufferSize: int  # 1024

#     # (floating point value of microvolts/bit for headstage channels, or volts/bit for ADC channels)
#     bitVolts: int | float

#     # extend infomation from setting.xml
#     lowCut: int | float = 0
#     highCut: int | float = 0
#     ID: int = 0

#     @field_validator("date_created", mode="before")
#     def parse_date_created(cls, value):
#         return datetime.strptime(value, "%d-%b-%Y %H%M%S")

# def load(filepath, dtype=float):

#     # redirects to code for individual file types
#     if 'continuous' in filepath:
#         data = loadContinuous(filepath, dtype)
#     elif 'spikes' in filepath:
#         data = loadSpikes(filepath)
#     elif 'events' in filepath:
#         data = loadEvents(filepath)
#     else:
#         raise Exception(
#             "Not a recognized file type. Please input a .continuous, .spikes, or .events file")

#     return data


def _experimentSuffix(file_name: str) -> str:
    """'' for files of the first acquisition, '_2', '_3', ... for later ones.

    Stopping and restarting acquisition resets the clock, and Open Ephys adds this
    suffix to every file name. Files with different suffixes must not be combined.
    """
    base = os.path.splitext(os.path.basename(file_name))[0]
    # without the processor number, so that 100_1 is channel 1, not acquisition 1
    base = re.sub(r'^\d+_', '', base)
    match = re.search(r'.(_\d+)$', base)
    return match.group(1) if match else ''


def getFilesInFolder(dir_path: str):
    """List the data files of one acquisition in a folder: the first one there is.

    To convert a later acquisition, move its files (with the same suffix, including
    messages_2.events and settings_2.xml) to a folder of their own.
    """
    file_list = [os.path.join(dir_path, file_name)
                 for file_name in os.listdir(dir_path)]
    files = []
    for file_path in file_list:
        ext = os.path.splitext(file_path)[1]
        if ext in _FILE_EXTENSIONS:
            if not _NON_DATA_FILES.match(os.path.basename(file_path)):
                files.append(file_path)

    suffixes = sorted({_experimentSuffix(file_path) for file_path in files},
                      key=lambda suffix: int(suffix[1:] or 1))
    if len(suffixes) > 1:
        logger.warning(f'{dir_path} holds {len(suffixes)} separate acquisitions, each with '
                       'its own clock. Only the first is read. Move files ending in '
                       f'{", ".join(suffixes[1:])} to their own folders to convert them.')
        files = [file_path for file_path in files
                 if _experimentSuffix(file_path) == suffixes[0]]

    return files


def loadOpenephysHeader(file_list: list[str]):
    """Load header of given Openephys format files as Pyephys format

    Args:
        file_list (list[str]): file path list.

    Returns:
        dict: Pyephys format headers
        {
            'FileHeader': [FileHeader_dict, ...],
            'RawsHeader': [(file path, RawsHeader_dict), ...],
            'EventsHeader': [(file path, EventsHeader_dict), ...],
        }
    """
    file_headers: list[dict] = []
    raws_headers: list[tuple[str, dict]] = []
    events_headers: list[tuple[str, dict]] = []
    spikes_headers: list[tuple[str, dict]] = []
    ch_index = 0
    already_exist_index = []
    for file_path in file_list:
        ext = os.path.splitext(file_path)[1]
        if ext in _FILE_EXTENSIONS:
            if _NON_DATA_FILES.match(os.path.basename(file_path)):
                continue

        if ext == '.continuous':
            file_header, raws_header = loadContinuousHeader(file_path)

            # assign ID if it doesn't have
            new_ID = None
            if raws_header.ID == -1:
                if raws_header.Name[:2] == 'CH':
                    new_ID = int(raws_header.Name[2:])
                else:
                    new_ID = 100 + ch_index
                    ch_index += 1

                while new_ID in already_exist_index:
                    new_ID = 100 + ch_index
                    ch_index += 1

                raws_header.ID = new_ID
                raws_header.Pin = new_ID
            if new_ID is None:
                already_exist_index.append(raws_header.ID)
            else:
                already_exist_index.append(new_ID)

            file_headers.append(file_header.model_dump())
            raws_headers.append((file_path, raws_header.model_dump()))

        if ext == '.events':
            file_header, events_header = loadEventsHeader(file_path)
            file_headers.append(file_header.model_dump())
            events_headers += [(file_path, header.model_dump())
                               for header in events_header]

        if ext == '.spikes':
            logger.warning('Not support load .spike files.')

    data = {}
    if file_headers:
        data['FileHeader'] = file_headers
    if raws_headers:
        data['RawsHeader'] = raws_headers
    if events_headers:
        data['EventsHeader'] = events_headers
    if spikes_headers:
        data['SpikesHeader'] = spikes_headers

    return data


def readOpenEphysHeader(file_name: str) -> OpenEphysHeader:
    """Read OpenEphysHeader

    Args:
        file_name (str): _description_

    Returns:
        OpenEphysHeader: _description_
    """
    header = {}
    with open(file_name, 'rb') as f:
        h = f.read(1024).decode().replace('\n', '').replace('header.', '')
        for item in h.split(';'):
            if '=' in item:
                splited_item = item.split(' = ')
                key = splited_item[0].strip()
                # header values are plain numbers or quoted strings
                value = ast.literal_eval(splited_item[1].strip())
                header[key] = value
            else:
                try:
                    value = int(item)
                    header['sampleRate'] = value
                except:
                    pass
    header = OpenEphysHeader.model_validate(header)
    return header


def loadContinuousHeader(file_name: str, dtype=_CONTINUOUS_RECORD_DTYPE) -> tuple[FileHeader, RawsHeader]:
    """Load header of given Openephys continuous format file, and convert to Pyephys format.

    Args:
        file_name (str): _description_
        dtype (_type_, optional): _description_. Defaults to _CONTINUOUS_RECORD_DTYPE.

    Returns:
        tuple[FileHeader, RawsHeader]: _description_
    """
    header = readOpenEphysHeader(file_name)

    pid = None
    if re.findall(r'(^[0-9]+)_', os.path.basename(file_name)):
        pid = int(re.findall(r'(^[0-9]+)_',
                             os.path.basename(file_name))[0])

        # get extend infomation
    file_path = os.path.split(file_name)[0]
    xml_file = os.path.join(
        file_path, f'settings{_experimentSuffix(file_name)}.xml')
    if not os.path.isfile(xml_file):
        xml_file = os.path.join(file_path, 'settings.xml')

    root = None
    if os.path.isfile(xml_file):
        root = ET.parse(xml_file).getroot()
    else:
        logger.warning(f'No settings.xml beside {file_name}. '
                       'Filter cutoffs are unknown (saved as 0) and the ID is '
                       'taken from the channel name.')
        header.ID = -1

    if pid is not None and root is not None:
        try:
            search = ".//PROCESSOR[@NodeId='{}']/EDITOR".format(pid)
            finfo = root.findall(search)[0].attrib
        except IndexError:
            try:
                search = ".//PROCESSOR[@nodeId='{}']/EDITOR".format(pid)
                finfo = root.findall(search)[0].attrib
            except IndexError:
                finfo = {}
                finfo['LowCut'] = 0
                finfo['HighCut'] = 0
        header.lowCut = float(finfo['LowCut'])
        header.highCut = float(finfo['HighCut'])

        try:
            search = ".//PROCESSOR[@NodeId='{}']/CHANNEL_INFO/CHANNEL[@name='{}']".format(
                pid, header.channel)
            chinfo = root.findall(search)[0].attrib
        except IndexError:
            chinfo = {}
            chinfo['number'] = -1
        header.ID = int(chinfo['number'])

    # create FileHeader
    file_header = FileHeader(FullFileName=file_name,
                             DateTime=header.date_created,
                             RecordingSystem='OpenEphys',
                             HeaderLength=NUM_HEADER_BYTES,
                             FileMajorVersion=int(
                                 str(header.version).split('.')[0]),
                             FileMinorVersion=int(
                                 str(header.version).split('.')[1]),
                             NumChannels=1,
                             )

    if header.bitVolts == 0.195:
        SigUnits = 'uV'
        MaxAnalogValue = 5000
        MinAnalogValue = -5000
        MaxDigValue = 2**15 - 1
        MinDigValue = -2**15
    else:
        SigUnits = 'V'
        MaxAnalogValue = 5
        MinAnalogValue = -5
        MaxDigValue = 2**15 - 1
        MinDigValue = -2**15

    # try:
    #     sample_data = np.memmap(file_name, offset=NUM_HEADER_BYTES,
    #                             dtype=dtype)
    # except:
    #     logger.warning(
    #         'Size of available data is not a multiple of the data-type size')
    #     n_records = int(os.stat(file_name).st_size /
    #                     dtype.itemsize)
    #     sample_data = np.memmap(file_name, offset=NUM_HEADER_BYTES,
    #                             dtype=dtype, shape=(n_records, 1))

    raws_header = RawsHeader(ADC=header.bitVolts,
                             Bank=pid if pid is not None else 0,
                             ID=header.ID,
                             Pin=header.ID,
                             Name=header.channel,
                             SigUnits=SigUnits,

                             HighCutOff=header.highCut,
                             LowCutOff=header.lowCut,
                             MaxAnalogValue=MaxAnalogValue,
                             MinAnalogValue=MinAnalogValue,
                             MaxDigValue=MaxDigValue,
                             MinDigValue=MinDigValue,
                             #  NumRecords=len(data),
                             SamplingFreq=header.sampleRate,
                             )
    return (file_header, raws_header)


def loadEventsHeader(file_name: str, dtype=_EVENT_RECORD_DTYPE) -> tuple[FileHeader, list[EventsHeader]]:
    """Load header of given Openephys events format file, and convert to Pyephys format.

    Args:
        file_name (str): _description_
        dtype (_type_, optional): _description_. Defaults to _EVENT_RECORD_DTYPE.

    Returns:
        tuple[FileHeader, list[EventsHeader]]: _description_
    """
    header = readOpenEphysHeader(file_name)
    if header.sampleRate == 0:
        # Open Ephys 0.6 and later leave it out of the header of .events files
        header.sampleRate = _getSamplingFreq(file_name)
    events = np.memmap(file_name, dtype=dtype, offset=NUM_HEADER_BYTES)

    # events = np.fromfile(in_file, dtype=dtype)

    banks = events['processorid']
    del events
    file_header = FileHeader(FullFileName=file_name,
                             DateTime=header.date_created,
                             RecordingSystem='OpenEphys',
                             HeaderLength=NUM_HEADER_BYTES,
                             FileMajorVersion=int(
                                 str(header.version).split('.')[0]),
                             FileMinorVersion=int(
                                 str(header.version).split('.')[1]),
                             NumChannels=1,
                             )
    events_headers: list[EventsHeader] = []
    # generating different events data for banks
    for bank in np.unique(banks):
        events_header = EventsHeader(ADC=header.bitVolts,
                                     Bank=bank,
                                     ID=bank,
                                     Name=header.channel,
                                     SigUnits='ticks',

                                     NumRecords=np.sum(banks == bank),
                                     #  NumUnits=len(units_name),
                                     SamplingFreq=header.sampleRate,
                                     )
        events_headers.append(events_header)

    return (file_header, events_headers)


def loadContinuous(file_name: str, dtype=_CONTINUOUS_RECORD_DTYPE) -> np.ndarray:
    """Load data of given Openephys continuous format file.

    Args:
        file_name (str): _description_
        dtype (_type_, optional): _description_. Defaults to _CONTINUOUS_RECORD_DTYPE.

    Returns:
        np.ndarray: data
    """

    logger.info("Loading continuous data...")

    with open(file_name, 'rb') as in_file:
        in_file.seek(NUM_HEADER_BYTES)
        continuous = np.fromfile(in_file, dtype=dtype)
        if not _recordsAreIntact(continuous):
            logger.warning(f'{file_name} is damaged: its samples can not be trusted. '
                           'Old Open Ephys versions wrote channels with the same '
                           'name (AUX1 of two headstages) into one file.')
        data = continuous['records'].flatten()

    return data


def loadTimestamps(file_name: str, dtype=_CONTINUOUS_RECORD_DTYPE) -> np.ndarray:
    """Load data of given Openephys continuous format file.

    Args:
        file_name (str): _description_
        dtype (_type_, optional): _description_. Defaults to _CONTINUOUS_RECORD_DTYPE.

    Returns:
        np.ndarray: data
    """

    logger.info("Loading continuous data...")

    time_first_point = _getTimeFirstPoint(file_name)
    with open(file_name, 'rb') as in_file:
        in_file.seek(NUM_HEADER_BYTES)
        continuous = np.fromfile(in_file, dtype=dtype)
        if not _recordsAreIntact(continuous):
            # its timestamps would give every spike an impossible time
            raise ValueError(f'{file_name} is damaged.')

        timestamps = continuous['timestamp'].flatten() - time_first_point
        expanded_timestamps = timestamps[:, np.newaxis] + \
            np.arange(SAMPLES_PER_RECORD)
        expanded_timestamps = expanded_timestamps.flatten()

        expanded_timestamps = _compressTimestamps(expanded_timestamps)

    return expanded_timestamps


def loadEvents(file_name: str, bank: int, dtype=_EVENT_RECORD_DTYPE):
    """Load data of given Openephys events format file.

    Args:
        file_name (str): _description_
        dtype (_type_, optional): _description_. Defaults to _EVENT_RECORD_DTYPE.

    Returns:
        dict[int, list[tuple[str, np.ndarray, np.ndarray]]]: (unit name, timestamps, index) of each event unit by bank.
        {
            'unitHeader':  (pd.DataFrame) unit header,
            "unitID": (np.ndarray) unitID of all timestamps,
            "timestamps": (np.ndarray) timestamps
        }
    """
    logger.info('loading events...')
    data = {}
    time_first_point = _getTimeFirstPoint(file_name)
    header = readOpenEphysHeader(file_name)
    with open(file_name, 'rb') as in_file:
        in_file.seek(NUM_HEADER_BYTES)
        events = np.fromfile(in_file, dtype=dtype)

        banks = events['processorid']

        # generating units for Event
        ev_per_bank = events[banks == bank]
        if len(ev_per_bank) < 1:
            return

    # getting  timestamps
    timestamps = ev_per_bank['timestamp'] - time_first_point
    # trying to compress data
    timestamps = _compressTimestamps(timestamps)
    channels = ev_per_bank['channel']
    types = ev_per_bank['eventtype']
    stati = ev_per_bank['eventid']
    stati_word = ['Off', 'On']

    # separating units by channel, type and id (0 or 1)
    records = []
    event_unit_ID = 0
    unitID = np.zeros(len(timestamps))
    for channel in np.unique(channels):
        for type_ in np.unique(types):
            for status in np.unique(stati):
                units_ind = (channel == channels) & \
                    (type_ == types) & \
                    (status == stati)
                units_ind = np.where(units_ind)[0]
                if units_ind.size > 0:
                    records.append({
                        'ID': event_unit_ID,
                        'Name': "{}_Chan_{:02d}_{}_{}".format(header.channel,
                                                              channel, type_,
                                                              stati_word[status]),
                        'NumRecords': len(units_ind),
                        'ParentID': bank,
                        'ParentType': 'Events',
                        'Type': 'Events'
                    })
                    unitID[units_ind] = event_unit_ID
                    event_unit_ID += 1

    return {"unitHeader":  pd.DataFrame.from_records(records),
            "unitID": unitID,
            "timestamps": timestamps}


def _compressTimestamps(timestamps: np.ndarray) -> np.ndarray:
    """Store timestamps as int32 when every value fits, otherwise keep int64.

    int32 holds up to 2**31 - 1 samples, about 19.9 hours at 30 kHz.
    """
    limits = np.iinfo(np.int32)
    if timestamps.min() >= limits.min and timestamps.max() <= limits.max:
        return timestamps.astype(np.int32)
    return timestamps


def _recordsAreIntact(records: np.ndarray) -> bool:
    """Whether every record has the expected length and end marker."""
    return bool((records['nsamples'] == SAMPLES_PER_RECORD).all()
                and (records['marker'] == RECORD_MARKER).all())


def _getSamplingFreq(file_name: str) -> int:
    """Sampling rate of an .events file, from a .continuous file of the same stream."""
    folder = os.path.split(file_name)[0]
    suffix = _experimentSuffix(file_name)
    stream = os.path.basename(file_name).removesuffix(f'{suffix}.events') + '_'
    names = [name for name in sorted(os.listdir(folder or '.'))
             if name.endswith('.continuous') and _experimentSuffix(name) == suffix]
    names.sort(key=lambda name: not name.startswith(stream))
    for name in names:
        return readOpenEphysHeader(os.path.join(folder, name)).sampleRate
    logger.warning(f'The sampling rate of {file_name} is unknown (saved as 0).')
    return 0


def _getFirstContinuousTimestamp(folder: str, suffix: str = '') -> int | None:
    """First recorded timestamp of one acquisition, read from its .continuous files.

    Uses the first CH file, which is also where the global timestamps come from.
    Returns None if the folder has no .continuous file with data.
    """
    names = sorted(name for name in os.listdir(folder or '.')
                   if name.endswith('.continuous')
                   and _experimentSuffix(name) == suffix)
    names.sort(key=lambda name: 'CH' not in name)
    for name in names:
        path = os.path.join(folder, name)
        if os.stat(path).st_size < NUM_HEADER_BYTES + _CONTINUOUS_RECORD_DTYPE.itemsize:
            continue
        first = np.fromfile(path, dtype=_CONTINUOUS_RECORD_DTYPE, count=1,
                            offset=NUM_HEADER_BYTES)
        return int(first['timestamp'][0])
    return None


def _getTimeFirstPoint(file_name: str) -> int | float:
    '''
    Finds the time of first point for openephys data
    :param file_name:
    :type file_name:
    '''

    # trying to find messages.events, or messages_2.events for a later acquisition
    location = os.path.split(file_name)[0]
    _, ext = os.path.splitext(file_name)

    suffix = _experimentSuffix(file_name)
    msg_ev_file = os.path.join(location, f'messages{suffix}.events')
    if os.path.isfile(msg_ev_file):
        with open(msg_ev_file, 'r') as text_file:
            text = text_file.read()
            search = re.search(r'start time: (\d+)@', text)
            if search is not None:
                return int(search.group(1))
            else:
                search = re.search(r'\n(\d+), Start Time ', text)
                if search is not None:
                    return int(search.group(1))

    # Without a start time, every file in the folder must still share one zero.
    # The first event is not that zero: it can come long after the recording starts.
    time_first_point = _getFirstContinuousTimestamp(location, suffix)
    if time_first_point is not None:
        logger.warning('No start time in messages.events. '
                       'Using the first sample of the recording as time zero.')
        return time_first_point

    if os.stat(file_name).st_size <= NUM_HEADER_BYTES:
        return

    logger.warning('No start time in messages.events and no .continuous file. '
                   f'Using the first record of {file_name} as time zero.')

    if ext == '.continuous':
        with open(file_name, 'r') as data_file:
            data_map = np.memmap(
                data_file, _CONTINUOUS_RECORD_DTYPE, 'r', NUM_HEADER_BYTES)
            return data_map[0]['timestamp']

    if ext == '.events':
        with open(file_name, 'r') as data_file:
            data_map = np.memmap(
                data_file, _EVENT_RECORD_DTYPE, 'r', NUM_HEADER_BYTES)
            # pdb.set_trace()
            return data_map[0][0]

    if ext == '.spikes':
        with open(file_name, 'r') as data_file:
            data_map = np.memmap(
                data_file, _SPIKE_RECORD_DTYPE, 'r', NUM_HEADER_BYTES)
            return data_map[0][1]


if __name__ == '__main__':
    pass
    data = loadTimestamps(
        r'C:\Users\harry\Downloads\Record\Record\100_CH1.continuous')
    # print(data)
    # data = loadContinuousHeader(
    #     r'C:\Users\harry\Desktop\Lab\Project_spikesorter\PySortGUI\data\MX6-22_2020-06-17_17-07-48_no_ref\100_CH2.continuous')
    # file_list = getFilesInFolder(
    #     r'C:\Users\harry\Desktop\Lab\Project_spikesorter\PySortGUI\data\MX6-22_2020-06-17_17-07-48_no_ref')
    # data = loadOpenephysHeader(file_list)
    # file_header, events_headers, ts, index, units_name = data
    # data = readOpenEphysHeader(
    #     r'C:\Users\harry\Desktop\Lab\Project_spikesorter\PySortGUI\data\MX6-22_2020-06-17_17-07-48_no_ref\100_CH2.continuous')
    print(data)
    # a = {'format': "'Open Ephys Data Format'", ' version': '0.4', ' header_bytes': '1024',
    #      'description': "'each record contains one 64-bit timestamp, one 16-bit sample count (N), 1 uint16 recordingNumber, N 16-bit samples, and one 10-byte record marker (0 1 2 3 4 5 6 7 8 255)'", ' date_created': "'17-Jun-2020 170748'", 'channel': "'CH1'", 'channelType': "'Continuous'", 'sampleRate': '30000', 'blockLength': '1024', 'bufferSize': '1024', 'bitVolts': '0.195'}
    # b = {'format': "'Open Ephys Data Format'"}
    # OpenEphysHeader.model_validate(b)
