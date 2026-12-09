"""Direct archive loading must bypass Python OpenFHE and retain file lifetimes."""
from contextlib import closing
from pathlib import Path
import shutil
from unittest.mock import Mock, patch
import zipfile

import pytest

from heferl.fhe_profile import PipelineProfiler
from heferl.fides_backend import FidesContext, GPUCiphertext
from heferl.fhe_worker import FHEWorker
from heferl.storage import download_cached_chunk_archive, iter_chunk_files_from_archive


def test_archive_download_is_cached_atomically(tmp_path):
    source = tmp_path / 'source.zip'
    with zipfile.ZipFile(source, 'w') as archive:
        archive.writestr('meta.json', '{"version":1,"chunk_sizes":[8,3],"num_features":1}')
    fs = Mock()
    fs.get.side_effect = lambda key, target: shutil.copyfile(source, target)

    first = download_cached_chunk_archive(fs, 'bucket', 'prepared-hash/worker_0', tmp_path/'cache')
    second = download_cached_chunk_archive(fs, 'bucket', 'prepared-hash/worker_0', tmp_path/'cache')

    assert first == second
    assert first[1:] == ([8, 3], 1)
    assert Path(first[0]).is_file()
    fs.get.assert_called_once()


def test_worker_close_preserves_cached_archive(tmp_path, monkeypatch):
    archive = tmp_path/'cache'/'data.zip'
    archive.parent.mkdir()
    archive.write_text('cached')
    worker = FHEWorker.__ray_metadata__.modified_class.__new__(
        FHEWorker.__ray_metadata__.modified_class)
    worker.cc = None
    worker.gpu_chunks = []
    worker.data_archive_path = archive
    worker.worker_id = 0
    worker.profiler = PipelineProfiler(scope='worker:0')
    worker._report = Mock(return_value={})
    monkeypatch.setenv('FHE_ARCHIVE_CACHE_DIR', str(archive.parent))

    worker.close()

    assert archive.read_text() == 'cached'


def test_direct_gpu_chunk_loading(tmp_path):
    archive_path = tmp_path / 'data.zip'
    with zipfile.ZipFile(archive_path, 'w') as archive:
        archive.writestr('meta.json', '{}')
        for chunk in range(2):
            archive.writestr(f'chunk_{chunk}_x_0.bin', f'x{chunk}')
            archive.writestr(f'chunk_{chunk}_y.bin', f'y{chunk}')
    context = FidesContext.__new__(FidesContext)
    context.process = None
    loaded = []
    paths = []

    def request(op, path):
        assert op == 'load_timed'
        paths.append(Path(path))
        loaded.append(Path(path).read_text())
        return f'{len(loaded)} 0.01 0.02'

    context._request = request
    worker = FHEWorker.__ray_metadata__.modified_class.__new__(
        FHEWorker.__ray_metadata__.modified_class)
    worker.cc = context
    worker.gpu_chunks = None
    worker.profiler = PipelineProfiler(scope='worker:0')
    worker.data_archive_path = archive_path
    worker.chunk_sizes = [8, 3]
    worker.num_features = 1
    with patch('heferl.storage.DeserializeCiphertext', side_effect=AssertionError('CPU deserialization')):
        with closing(worker._chunks(run_round=2)) as chunks:
            for expected_rows in [8, 3]:
                features, target, rows = next(chunks)
                assert rows == expected_rows
                assert isinstance(features[0], GPUCiphertext)
                assert isinstance(target, GPUCiphertext)
                assert all(path.exists() for path in paths)
    assert loaded == ['x0', 'y0', 'x1', 'y1']
    assert all(not path.exists() for path in paths)
    events = worker.profiler.events
    assert sum(e['seconds'] for e in events if e['step'] == 'native_deserialize_ciphertext') == pytest.approx(.04)
    assert sum(e['seconds'] for e in events if e['step'] == 'gpu_load_ciphertext') == pytest.approx(.08)
    assert all(e['round'] == 2 for e in events)

    # Unexpected archive entries must fail before extraction.
    with zipfile.ZipFile(archive_path, 'a') as archive:
        archive.writestr('../unexpected.bin', 'bad')
    with closing(iter_chunk_files_from_archive(archive_path, [8, 3], 1)) as chunks:
        with pytest.raises(ValueError, match='Unexpected'):
            next(chunks)


def test_fused_gradient_protocol_uses_one_request_per_chunk():
    context = FidesContext.__new__(FidesContext)
    context.process = None
    requests = []

    def request(op, *args):
        requests.append((op, *args))
        return '20 21 22' if op == 'gradient_finish' else ''

    context._request = request
    weights = [GPUCiphertext(context, 1), GPUCiphertext(context, 2)]
    bias = GPUCiphertext(context, 3)
    features = [GPUCiphertext(context, 4), GPUCiphertext(context, 5)]
    target = GPUCiphertext(context, 6)

    context.gradient_begin(weights, bias)
    context.gradient_accumulate(features, target, 7)
    totals, total_bias = context.gradient_finish()

    assert requests == [
        ('gradient_begin', 2, 1, 2, 3),
        ('gradient_accumulate', 2, 4, 5, 6, 7),
        ('gradient_finish',),
    ]
    assert [value.handle for value in totals] == [20, 21]
    assert total_bias.handle == 22


def test_native_prefetch_protocol_and_profile():
    context = FidesContext.__new__(FidesContext)
    context.process = None
    context._request = Mock(return_value='0.03 0.02 10 11')
    profile = PipelineProfiler()
    values = context.load_files_prefetched(['feature.bin', 'target.bin'], profile, chunk=2)
    context._request.assert_called_once_with(
        'load_prefetched', 2, 'feature.bin', 'target.bin')
    assert [value.handle for value in values] == [10, 11]
    assert [(event['step'], event['seconds'], event['chunk']) for event in profile.events] == [
        ('native_prefetch_deserialize_work', .03, 2), ('gpu_load_ciphertext', .02, 2)]
    context._request.return_value = '0.03 0.02 10'
    with pytest.raises(RuntimeError, match='Invalid prefetched'):
        context.load_files_prefetched(['feature.bin', 'target.bin'], profile)


@pytest.mark.parametrize('prefetch', [True, False])
def test_worker_uses_native_prefetch_with_extraction_threads(tmp_path, monkeypatch, prefetch):
    monkeypatch.setenv('FHE_PRELOAD_THREADS', '4')
    monkeypatch.setenv('FHE_GPU_LOAD_PREFETCH', '1' if prefetch else '0')
    archive_path = tmp_path / 'data.zip'
    with zipfile.ZipFile(archive_path, 'w') as archive:
        archive.writestr('meta.json', '{}')
        archive.writestr('chunk_0_x_0.bin', 'x')
        archive.writestr('chunk_0_y.bin', 'y')
    context = FidesContext.__new__(FidesContext)
    context.process = None

    def load(paths, profiler, **metadata):
        assert [Path(path).read_text() for path in paths] == ['x', 'y']
        return ['feature-handle', 'target-handle']

    context.load_files_prefetched = Mock(side_effect=load)
    context.load_file = Mock(side_effect=['feature-handle', 'target-handle'])
    worker = FHEWorker.__ray_metadata__.modified_class.__new__(
        FHEWorker.__ray_metadata__.modified_class)
    worker.cc, worker.gpu_chunks = context, None
    worker.profiler = PipelineProfiler()
    worker.data_archive_path, worker.chunk_sizes, worker.num_features = archive_path, [8], 1
    assert list(worker._chunks()) == [(['feature-handle'], 'target-handle', 8)]
    if prefetch:
        context.load_file.assert_not_called()
        paths = context.load_files_prefetched.call_args.args[0]
    else:
        context.load_files_prefetched.assert_not_called()
        assert context.load_file.call_count == 2
        paths = [call.args[0] for call in context.load_file.call_args_list]
    assert all(not Path(path).exists() for path in paths)


def test_gpu_preload_reuses_handles_and_invalidates_on_version_change(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock

    cls = FHEWorker.__ray_metadata__.modified_class
    worker = cls.__new__(cls)
    worker.worker_id = 0
    worker.cfg = SimpleNamespace(bucket='test', run_id='test', data_run_id=None, gpu_preload=True)
    worker.fs = None
    worker.profiler = PipelineProfiler(scope='worker:0')
    worker.cc = FidesContext.__new__(FidesContext)
    worker.cc.process = None
    worker.cc.synchronize = Mock()
    worker.cc.load_file = Mock(side_effect=lambda *a, **k: object())
    worker.data_version = -1
    worker.data_archive_path = None
    worker.gpu_chunks = None
    paths = [tmp_path / 'v1.zip', tmp_path / 'v2.zip']
    for path in paths:
        with zipfile.ZipFile(path, 'w') as archive:
            archive.writestr('meta.json', '{}')
            archive.writestr('chunk_0_x_0.bin', 'x')
            archive.writestr('chunk_0_y.bin', 'y')
    with patch('heferl.fhe_worker.get_json', return_value={'data_version': 1}) as manifest, \
         patch('heferl.fhe_worker.download_chunk_archive', side_effect=[(paths[0], [3], 1), (paths[1], [3], 1)]) as download:
        worker._sync_data()
        first = list(worker._chunks())
        worker._sync_data()
        assert list(worker._chunks())[0] is first[0]
        assert worker.cc.load_file.call_count == 2
        assert download.call_count == 1
        manifest.return_value = {'data_version': 2}
        worker._sync_data()
        assert list(worker._chunks())[0] is not first[0]
        assert worker.cc.load_file.call_count == 4
        assert not paths[0].exists()

        # Disabling preloading keeps repeated passes on the streaming path.
        worker.cfg.gpu_preload = False
        worker.data_version = -1
        download.side_effect = [(paths[1], [3], 1)]
        worker.data_archive_path = None
        worker._sync_data()
        assert worker.gpu_chunks is None
        list(worker._chunks())
        list(worker._chunks())
        assert worker.cc.load_file.call_count == 8
