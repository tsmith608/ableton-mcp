import types
import pytest
from tests.test_remote_script_bridge import _load_script_module, make_instance
from tests.test_integrated_mixer import Param


class Envelope:
    def __init__(self): self.steps = []
    def insert_step(self, time, duration, value): self.steps.append((time, duration, value))
    def value_at_time(self, time):
        return next(v for t, d, v in reversed(self.steps) if t <= time + 1e-9)


class Clip:
    name, loop_start, loop_end = 'C', 0.0, 16.0
    def __init__(self): self.envelopes = {}
    def automation_envelope(self, p): return self.envelopes.get(id(p))
    def create_automation_envelope(self, p): return self.envelopes.setdefault(id(p), Envelope())
    def clear_envelope(self, p): self.envelopes.pop(id(p), None)


@pytest.fixture
def live():
    rs = _load_script_module(); inst = make_instance(rs)
    cutoff = Param(.5, 0, 1); cutoff.name = 'Frequency'
    cutoff.str_for_value = lambda v: '%s Hz' % (20 + v * 980)
    mode = Param(0, 0, 3); mode.name = 'Mode'; mode.is_quantized = True
    device = types.SimpleNamespace(name='Auto Filter', class_name='AutoFilter', parameters=[cutoff, mode], can_have_chains=False)
    volume = Param(.5)
    volume.str_for_value = lambda v: '-inf dB' if v == 0 else '%.2f dB' % (-60 + v * 66)
    clip = Clip()
    track = types.SimpleNamespace(name='T', devices=[device], clip_slots=[types.SimpleNamespace(has_clip=True, clip=clip)],
        mixer_device=types.SimpleNamespace(volume=volume, panning=Param(0, -1, 1), sends=[Param(.2)]))
    inst._song = types.SimpleNamespace(tracks=[track])
    ids = {'target_id': inst._identity_for(track), 'clip_index': 0, 'clip_id': inst._identity_for(clip)}
    filt = dict(ids, parameter='device', device_path=[0], device_id=inst._identity_for(device),
                parameter_index=0, parameter_id=inst._identity_for(cutoff))
    return rs, inst, clip, track, cutoff, mode, ids, filt


def done(op):
    result = op.poll(); op.close(); return result


def test_filter_sweep_covers_clip_and_hits_endpoints(live):
    rs, inst, clip, track, cutoff, mode, ids, filt = live
    points = [{'time': 4, 'display_value': '20 Hz'}, {'time': 12, 'display_value': '1 kHz'}]
    result = done(inst._cmd_write_automation(dict(filt, points=points, resolution=.5)))
    steps = clip.automation_envelope(cutoff).steps
    assert result['verified'] and result['steps'] == len(steps) == 18
    assert steps[0][:2] == (0, 4) and steps[-1][0] + steps[-1][1] == 16
    assert all(abs(a[0] + a[1] - b[0]) < 1e-9 for a, b in zip(steps, steps[1:]))
    assert steps[1][2] == pytest.approx(0, abs=1e-6) and steps[-1][2] == pytest.approx(1, abs=1e-6)
    assert [v for _, _, v in steps] == sorted(v for _, _, v in steps)


def test_volume_fade_in_db_and_send_and_pan(live):
    rs, inst, clip, track, cutoff, mode, ids, filt = live
    done(inst._cmd_write_automation(dict(ids, parameter='volume', points=[{'time': 0, 'display_value': '-inf dB'}, {'time': 16, 'display_value': '0 dB'}])))
    values = clip.automation_envelope(track.mixer_device.volume).steps
    assert values[0][2] == 0 and values[-1][2] == pytest.approx(60 / 66., abs=1e-3)
    done(inst._cmd_write_automation(dict(ids, parameter='send', send_index=0, points=[{'time': 0, 'value': 1}])))
    done(inst._cmd_write_automation(dict(ids, parameter='panning', points=[{'time': 0, 'value': -1, 'hold': True}, {'time': 8, 'value': 1}])))
    assert clip.automation_envelope(track.mixer_device.panning).steps == [(0, 8, -1), (8, 8, 1)]


def test_quantized_parameter_steps(live):
    rs, inst, clip, track, cutoff, mode, ids, filt = live
    args = dict(filt, parameter_index=1, parameter_id=inst._identity_for(mode))
    done(inst._cmd_write_automation(dict(args, points=[{'time': 0, 'value': 0}, {'time': 8, 'value': 3}])))
    assert clip.automation_envelope(mode).steps == [(0, 8, 0), (8, 8, 3)]


@pytest.mark.parametrize('extra', [
    {'points': []}, {'points': [{'time': 17, 'value': 0}]}, {'points': [{'time': 0, 'value': 2}]},
    {'points': [{'time': 4, 'value': 0}, {'time': 4, 'value': 1}]}, {'points': [{'time': 0}]},
    {'points': [{'time': 0, 'value': 0}], 'clip_id': 'stale'}, {'points': [{'time': 0, 'value': 0}], 'parameter': 'tempo'}])
def test_bad_requests_write_nothing(live, extra):
    rs, inst, clip, track, cutoff, mode, ids, filt = live
    with pytest.raises((ValueError, IndexError)): inst._cmd_write_automation(dict(filt, **extra))
    assert not clip.envelopes


def test_existing_automation_needs_replace_and_clear_removes_it(live):
    rs, inst, clip, track, cutoff, mode, ids, filt = live
    points = [{'time': 0, 'value': .2}]
    done(inst._cmd_write_automation(dict(filt, points=points)))
    with pytest.raises(rs.CommandFailure, match='already automates'):
        inst._cmd_write_automation(dict(filt, points=[{'time': 0, 'value': .9}]))
    assert inst._cmd_get_automation(dict(filt, samples=2))['samples'][0]['value'] == .2
    done(inst._cmd_write_automation(dict(filt, points=[{'time': 0, 'value': .9}], replace=True)))
    assert inst._cmd_get_automation(filt)['samples'][-1]['value'] == .9
    assert done(inst._cmd_clear_automation(filt)) == {'cleared': True}
    assert not inst._cmd_get_automation(filt)['has_automation']


def test_failed_write_removes_partial_automation(live):
    rs, inst, clip, track, cutoff, mode, ids, filt = live
    def broken(self, *args): raise RuntimeError('no')
    clip.create_automation_envelope = lambda p: clip.envelopes.setdefault(id(p), type('E', (), {'insert_step': broken})())
    with pytest.raises(rs.CommandFailure): inst._cmd_write_automation(dict(filt, points=[{'time': 0, 'value': 0}]))
    assert not clip.envelopes


def test_rounded_frequency_display_resolves(live):
    rs, inst, clip, track, cutoff, mode, ids, filt = live
    def shown(v):
        hz = 26 * (19900 / 26.) ** v
        return '%.0f Hz' % hz if hz < 1000 else '%.2f kHz' % (hz / 1000)
    cutoff.str_for_value = shown
    for text in ('200 Hz', '8 kHz', '1 kHz', '26 Hz', '19.9 kHz', '999 Hz'):
        got, unit = inst._parse_display(shown(inst._value_for_display(cutoff, text)))
        want, _ = inst._parse_display(text)
        assert got == pytest.approx(want, rel=.002), text
