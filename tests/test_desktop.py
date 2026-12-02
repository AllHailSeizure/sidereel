"""Exercise native widgets and scene callbacks through the normal desktop workflow."""
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from sidereel.model import BodySpec, InitialBody, InitialSetup
from sidereel.persistence import setup_digest


@pytest.fixture(scope='module')
def qtapp():
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def window(qtapp):
    from sidereel.desktop import Observatory
    instance = Observatory()
    instance.timer.stop()
    instance.show()
    qtapp.processEvents()
    yield instance
    instance.dirty = False
    instance.close()
    qtapp.processEvents()


def open_solar(window, qtapp):
    window.choose_button.click()
    window.open_button.click()
    qtapp.processEvents()


def widget_point(window, world):
    """Matplotlib event pixels are physical; Qt mouse positions are logical."""
    from PyQt6.QtCore import QPoint
    display = window.scene.world_to_display(world)
    pixel = window.ax.transData.transform(display)
    ratio = float(getattr(window.canvas, 'device_pixel_ratio', 1) or 1)
    return QPoint(round(pixel[0]/ratio), round((window.figure.bbox.height-pixel[1])/ratio))


def test_launch_menu_then_frozen_solar_system(window, qtapp):
    assert window.session is None
    assert window.stack.currentWidget() is window.menu_page
    window.choose_button.click()
    assert window.stack.currentWidget() is window.library_page
    assert window.session is None
    window.open_button.click()
    qtapp.processEvents()
    assert window.setup.name == 'Solar System'
    assert len(window.prepared.body_ids) == 9
    assert window.editing and not window.running
    assert window.prepared.system.time == 0
    assert len(window.context_points.get_offsets()) == 0
    assert not window.scene.reference_guides.get_visible()


def test_module_default_uses_desktop_entry(monkeypatch):
    from sidereel import desktop
    from sidereel.__main__ import main
    monkeypatch.setattr(desktop, 'main', lambda: 23)
    assert main([]) == 23


def test_dropdown_info_add_then_scene_placement(window, qtapp):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    open_solar(window, qtapp)
    original = setup_digest(window.setup)
    window.tabs.setCurrentIndex(1)
    window.catalog.type_combo.setCurrentText('Other')
    window.catalog.body_combo.setCurrentIndex(window.catalog.body_combo.findData('vesta'))
    qtapp.processEvents()
    assert window.catalog.information.name.text() == 'Vesta'
    window.catalog.add_button.click()
    assert window.pending_body is not None
    assert setup_digest(window.setup) == original
    offset = np.zeros(window.prepared.system.r.shape[1])
    offset[:2] = (2.1, 1.2)
    world = window.prepared.system.r[0]+offset
    QTest.mouseClick(window.canvas, Qt.MouseButton.LeftButton, pos=widget_point(window, world))
    qtapp.processEvents()
    assert window.pending_body is None
    assert len(window.setup.bodies) == 10
    assert window.setup.bodies[-1].spec.name == 'Vesta'
    assert window.selected_id == window.setup.bodies[-1].id
    np.testing.assert_allclose(window.prepared.system.r[-1], world, atol=.05)
    assert len(window.original_setup.bodies) == 9


def test_escape_cancels_placement_without_editing(window, qtapp):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    open_solar(window, qtapp)
    before = setup_digest(window.setup)
    window.catalog.add_button.click()
    QTest.keyClick(window, Qt.Key.Key_Escape)
    qtapp.processEvents()
    assert window.pending_body is None
    assert setup_digest(window.setup) == before
    assert not window.dirty


@pytest.mark.parametrize('scale', ['1', '2'])
def test_scene_placement_works_at_device_scale(scale):
    env = os.environ.copy()
    env['QT_QPA_PLATFORM'] = 'offscreen'
    env['QT_SCALE_FACTOR'] = scale
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    completed = subprocess.run(
        [sys.executable, '-m', 'pytest', '-q', '--tb=line', '-p', 'no:cacheprovider',
         'tests/test_desktop.py::test_dropdown_info_add_then_scene_placement'],
        cwd=root, env=env, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stdout+'\n'+completed.stderr


def test_mass_edit_restore_and_undo_preserve_frozen_original(window, qtapp):
    open_solar(window, qtapp)
    original = setup_digest(window.original_setup)
    velocity = window.prepared.system.v.copy()
    window.select_body('sun')
    window.tabs.setCurrentIndex(2)
    window.properties.mass_factor.setValue(2)
    window.properties.apply_button.click()
    assert window.setup.bodies[0].spec.mass == 2
    np.testing.assert_array_equal(window.prepared.system.v, velocity)
    assert setup_digest(window.original_setup) == original
    window.original_button.click()
    assert setup_digest(window.setup) == original
    window.undo_button.click()
    assert window.setup.bodies[0].spec.mass == 2


def test_replace_body_keeps_starting_motion_and_identity(window, qtapp):
    open_solar(window, qtapp)
    window.select_body('jupiter')
    old_r, old_v = window.prepared.system.r.copy(), window.prepared.system.v.copy()
    widget = window.properties
    widget.replacement.setCurrentIndex(widget.replacement.findData('saturn'))
    widget.apply_button.click()
    index = window.prepared.body_ids.index('jupiter')
    assert window.prepared.body_specs[index].name == 'Saturn'
    np.testing.assert_array_equal(window.prepared.system.r, old_r)
    np.testing.assert_array_equal(window.prepared.system.v, old_v)


def test_run_step_and_reset_use_edited_starting_setup(window, qtapp):
    open_solar(window, qtapp)
    window.run_button.click()
    assert window.running and not window.editing
    assert window.tabs.isTabEnabled(1)
    assert not window.tabs.isTabEnabled(2)
    window.step_button.click()
    assert not window.running and window.prepared.system.time > 0
    window.reset_button.click()
    assert window.editing and window.prepared.system.time == 0
    assert window.tabs.isTabEnabled(1)


def test_selection_replaces_and_clears_contextual_guides(window, qtapp):
    window.open_experiment('earth-moon')
    qtapp.processEvents()
    window.select_body('earth')
    first = window.context_points.get_offsets().copy()
    assert len(first) == 2
    assert len(window.context_orbits.get_segments()) == 1
    window.select_body('moon')
    assert not np.allclose(window.context_points.get_offsets(), first)
    assert len(window.context_orbits.get_segments()) == 0
    window.select_body(None)
    assert len(window.context_points.get_offsets()) == 0
    assert not any(item.get_visible() for item in window.context_names)


def test_focus_frames_the_selected_planets_moon_without_changing_state(window, qtapp):
    window.open_experiment('earth-moon')
    qtapp.processEvents()
    window.select_body('earth')
    before = window.prepared.system.r.copy()
    old_width = np.ptp(window.ax.get_xlim())
    window.focus_button.click()
    assert np.ptp(window.ax.get_xlim()) < old_width/100
    assert window.following
    np.testing.assert_array_equal(window.prepared.system.r, before)


def test_planetary_view_shows_selected_planet_and_its_moon(window, qtapp):
    from PyQt6.QtCore import Qt
    window.open_experiment('earth-moon')
    before = window.prepared.system.r.copy()
    window.select_body('earth')
    assert window.planetary_button.isEnabled()
    window.planetary_button.click()
    assert window.planetary_id == 'earth'
    assert window.system_view_button.isVisible()
    assert window.scene.origin_id == 'earth'
    assert {window.body_list.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(window.body_list.count())} == {'earth', 'moon'}
    assert not window.scene.artists_by_id['sun'].get_visible()
    assert window.scene.artists_by_id['moon'].get_visible()
    assert len(window.context_orbits.get_segments()) == 1
    assert 'planetary view' in window.scene.heading.get_text()
    window.select_body('moon')
    assert window.selected_id == 'moon'
    assert window.system_view_button.isVisible()
    window.system_view_button.click()
    assert window.planetary_id is None
    assert not window.system_view_button.isVisible()
    assert window.scene.origin_id == 'sun'
    assert window.scene.artists_by_id['sun'].get_visible()
    np.testing.assert_array_equal(window.prepared.system.r, before)


def test_planetary_view_return_is_visible_without_a_moon(window, qtapp):
    from PyQt6.QtCore import Qt
    open_solar(window, qtapp)
    window.select_body('mercury')
    window.planetary_button.click()
    assert window.planetary_id == 'mercury'
    assert window.system_view_button.isVisible()
    assert {window.body_list.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(window.body_list.count())} == {'mercury'}
    window.system_view_button.click()
    assert window.planetary_id is None
    assert not window.system_view_button.isVisible()
    assert window.scene.artists_by_id['sun'].get_visible()


def test_planetary_view_membership_is_the_planet_and_its_moons(window, qtapp):
    from PyQt6.QtCore import Qt
    from sidereel.model import BodySpec
    from sidereel.templates import place_body
    window.open_experiment('earth-moon')
    earth = window.prepared.body_ids.index('earth')
    tracer = BodySpec('tracer', 'particle', 0., None)
    offset = np.zeros(window.prepared.system.r.shape[1])
    offset[:2] = (0.002, 0.001)
    velocity = tuple(0. for _ in range(offset.shape[0]))
    setup = place_body(window.setup, tracer, window.prepared.system.r[earth]+offset,
                       'earth', circular=False, velocity=velocity, body_id='tracer')
    window.install_experiment(setup)
    window.select_body('earth')
    window.planetary_button.click()
    listed = {window.body_list.item(i).data(Qt.ItemDataRole.UserRole)
              for i in range(window.body_list.count())}
    assert listed == window.visible_body_ids() == {'earth', 'moon'}
    assert window.scene.artists_by_id['earth'].get_visible()
    assert window.scene.artists_by_id['moon'].get_visible()
    assert not window.scene.particles.get_visible()
    window.select_body('tracer')
    assert window.selected_id is None


def test_save_reload_and_bad_load_are_transactional(window, qtapp, tmp_path):
    open_solar(window, qtapp)
    window.select_body('sun')
    window.properties.mass_factor.setValue(1.5)
    window.properties.apply_button.click()
    filename = tmp_path/'mine.json'
    window.save_to(filename)
    expected = setup_digest(window.setup)
    window.load_from(filename)
    assert setup_digest(window.setup) == expected
    assert window.editing and not window.dirty
    bad = tmp_path/'invalid.json'
    bad.write_text('{"invalid": true}')
    with pytest.raises(ValueError):
        window.load_from(bad)
    assert setup_digest(window.setup) == expected


def test_recordings_keep_their_source_when_edited_setup_changes(window, qtapp):
    open_solar(window, qtapp)
    original_digest = setup_digest(window.setup)
    window.duration.setValue(.01)
    window.stride.setValue(2)
    window.start_calculation()
    for _ in range(100):
        if window.calculation.done:
            break
        window.tick()
    assert window.calculation.done
    assert window.playback.recording.setup_digest == original_digest
    window.step_once()
    assert window.prepared.system.time > 0
    window.edit_starting_setup()
    window.select_body('sun')
    window.properties.mass_factor.setValue(2)
    window.properties.apply_button.click()
    edited_digest = setup_digest(window.setup)
    assert edited_digest != original_digest
    assert window.playback is None
    assert window.result_combo.currentIndex() == -1
    opened = window.session.recordings[0]
    window.result_combo.setCurrentIndex(0)
    assert window.playback.recording.setup_digest == original_digest
    assert window.prepared.system.time == opened.frames[0].time
    assert window.prepared.system.masses[0] == 1
    assert setup_digest(window.setup) == edited_digest
    window.edit_starting_setup()
    assert window.prepared.system.masses[0] == 2
    assert window.playback is None
    window.result_combo.blockSignals(True)
    window.result_combo.setCurrentIndex(0)
    window.result_combo.blockSignals(False)
    assert window.playback is None
    window.result_combo.activated.emit(0)
    assert window.playback.recording.setup_digest == original_digest
    assert window.prepared.system.time == opened.frames[0].time
    assert window.prepared.system.masses[0] == 1


def test_invalid_property_and_overlapping_placement_preserve_setup(window, qtapp):
    open_solar(window, qtapp)
    before = setup_digest(window.setup)
    window.select_body('sun')
    window.properties.fields['mass'].setText('-5')
    window.properties.apply_button.click()
    assert setup_digest(window.setup) == before
    window.catalog.add_button.click()
    window.place_at(window.prepared.system.r[0])
    assert window.pending_body is not None
    assert setup_digest(window.setup) == before
    window.cancel_interaction()


def test_hidden_velocity_arrow_does_not_change_starting_motion(window, qtapp):
    open_solar(window, qtapp)
    window.select_body('earth')
    tip = window.ax.transData.transform(window.velocity_tips['earth'])
    before = window.prepared.system.v.copy()
    undo = len(window.undo_stack)
    window.arrows_checkbox.setChecked(False)
    qtapp.processEvents()
    assert window.velocity_tips == {}
    window.on_press(SimpleNamespace(inaxes=window.ax, button=1, xdata=1., ydata=0., x=tip[0], y=tip[1]))
    moved = tip+(24, 0)
    window.on_motion(SimpleNamespace(inaxes=window.ax, xdata=1., ydata=0., x=moved[0], y=moved[1]))
    window.on_release(SimpleNamespace(inaxes=window.ax, xdata=1., ydata=0., x=moved[0], y=moved[1]))
    np.testing.assert_array_equal(window.prepared.system.v, before)
    assert len(window.undo_stack) == undo


def test_dragging_velocity_changes_starting_motion_only_on_release(window, qtapp):
    open_solar(window, qtapp)
    window.select_body('earth')
    i = window.prepared.body_ids.index('earth')
    before = window.prepared.system.v.copy()
    tip = window.ax.transData.transform(window.velocity_tips['earth'])
    window.on_press(SimpleNamespace(inaxes=window.ax, button=1, xdata=1., ydata=0., x=tip[0], y=tip[1]))
    moved = tip+(15, 5)
    window.on_motion(SimpleNamespace(inaxes=window.ax, xdata=1., ydata=0., x=moved[0], y=moved[1]))
    np.testing.assert_array_equal(window.prepared.system.v, before)
    window.on_release(SimpleNamespace(inaxes=window.ax))
    assert not np.allclose(window.prepared.system.v[i], before[i])
    assert window.prepared.system.time == 0


def test_asteroid_preset_has_editable_starting_particles(window, qtapp):
    window.open_experiment('asteroid-ring')
    qtapp.processEvents()
    window.select_body('asteroids:0')
    assert window.tabs.isTabEnabled(2)
    assert 'asteroids:0' in window.velocity_tips
    assert window.properties.body_id == 'asteroids:0'
    replacement = window.properties.replacement
    replacement.setCurrentIndex(replacement.findData('vesta'))
    window.properties.apply_button.click()
    index = window.prepared.body_ids.index('asteroids:0')
    assert window.prepared.body_specs[index].name == 'Vesta'


def _context_world(window):
    return window.scene.display_to_world(np.asarray(window.context_points.get_offsets(), dtype=float))


def test_desktop_labels_l4_ahead_of_motion_and_omits_it_without_revolution(window, qtapp):
    plus = np.array((.5, np.sqrt(3)/2))
    minus = np.array((.5, -np.sqrt(3)/2))
    window.install_experiment(InitialSetup('Sun Jupiter pair', (
        InitialBody('sun', BodySpec('Sun', 'star', 1., 1e-4, temperature=5772.), (0., 0.), (0., 0.)),
        InitialBody('jupiter', BodySpec('Jupiter', 'planet', 1e-3, 1e-4, color='#c9b27c', catalog_key='jupiter'),
                    (1., 0.), (0., 1.), 'sun'),
    ), .01))
    qtapp.processEvents()
    window.select_body('jupiter')
    np.testing.assert_allclose(_context_world(window)[0], plus)
    assert [item.get_text() for item in window.context_names] == ['L4', 'L5']

    window.install_experiment(InitialSetup('Sun Jupiter pair', (
        InitialBody('sun', BodySpec('Sun', 'star', 1., 1e-4, temperature=5772.), (0., 0.), (0., 0.)),
        InitialBody('jupiter', BodySpec('Jupiter', 'planet', 1e-3, 1e-4, color='#c9b27c', catalog_key='jupiter'),
                    (1., 0.), (0., -1.), 'sun'),
    ), .01))
    qtapp.processEvents()
    window.select_body('jupiter')
    np.testing.assert_allclose(_context_world(window)[0], minus)
    assert [item.get_text() for item in window.context_names] == ['L4', 'L5']

    window.install_experiment(InitialSetup('Sun Jupiter pair', (
        InitialBody('sun', BodySpec('Sun', 'star', 1., 1e-4, temperature=5772.), (0., 0.), (0., 0.)),
        InitialBody('jupiter', BodySpec('Jupiter', 'planet', 1e-3, 1e-4, color='#c9b27c', catalog_key='jupiter'),
                    (1., 0.), (0., 0.), 'sun'),
    ), .01))
    qtapp.processEvents()
    window.select_body('jupiter')
    np.testing.assert_allclose(_context_world(window), np.vstack((plus, minus)))
    texts = [item.get_text() for item in window.context_names]
    assert all('L4' not in text and 'L5' not in text and 'guide' in text.lower() for text in texts)
    note = window.context_note.get_text()
    assert 'no direction of revolution' in note
    assert 'L4' not in note and 'L5' not in note


def test_desktop_identifies_itself_as_sidereel(window, qtapp):
    from PyQt6.QtWidgets import QLabel
    assert window.windowTitle() == 'Sidereel'
    assert qtapp.applicationName() == 'Sidereel'
    assert qtapp.organizationName() == 'Sidereel'
    assert any(label.text() == 'Sidereel' for label in window.findChildren(QLabel))


def test_overlay_sidebar_covers_full_window_scene_without_resizing(window, qtapp):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    open_solar(window, qtapp)
    qtapp.processEvents()
    assert window.canvas.geometry() == window.workspace.rect()
    assert window.workspace.geometry().size() == window.stack.size()
    assert window.stack.geometry().size() == window.centralWidget().size()
    limits = (tuple(window.ax.get_xlim()), tuple(window.ax.get_ylim()))
    origin = np.asarray(window.ax.transData.transform((0., 0.)), dtype=float)
    assert window.sidebar.isVisible()
    assert window.sidebar.geometry().intersects(window.canvas.geometry())
    assert window.sidebar.width() < window.canvas.width()
    assert window.menu_button.accessibleName() == 'Menu'
    assert window.workspace.rect().contains(window.menu_button.geometry())
    assert window.menu_button.width() > 40
    window.menu_button.click()
    qtapp.processEvents()
    assert not window.sidebar.isVisible()
    assert window.menu_button.isVisible()
    assert window.canvas.geometry() == window.workspace.rect()
    assert (tuple(window.ax.get_xlim()), tuple(window.ax.get_ylim())) == limits
    np.testing.assert_allclose(window.ax.transData.transform((0., 0.)), origin)
    window.canvas.setFocus()
    QTest.keyClick(window.canvas, Qt.Key.Key_M)
    qtapp.processEvents()
    assert window.sidebar.isVisible()
    assert window.canvas.geometry() == window.workspace.rect()
    assert (tuple(window.ax.get_xlim()), tuple(window.ax.get_ylim())) == limits
    np.testing.assert_allclose(window.ax.transData.transform((0., 0.)), origin)
    window.name_field.setFocus()
    typed = window.name_field.text()
    QTest.keyClick(window.name_field, Qt.Key.Key_M)
    qtapp.processEvents()
    assert window.sidebar.isVisible()
    assert window.name_field.text() == typed + 'm'
    assert (tuple(window.ax.get_xlim()), tuple(window.ax.get_ylim())) == limits


def test_sidebar_heading_is_the_scenario_and_shows_simulated_time(window, qtapp):
    open_solar(window, qtapp)
    window.speed.setValue(2)
    window.step_button.click()
    qtapp.processEvents()
    assert window.heading_label.text() == 'Solar System'
    assert window.windowTitle() == 'Solar System'
    readout = window.time_readout.text()
    assert f'{window.prepared.system.time:,.3f}' in readout
    assert 'elapsed simulated years' in readout
    assert '2' in readout and 'simulated years per second' in readout
    joined = '\n'.join(widget.text() for widget in window.findChildren(type(window.heading_label)))
    for phrase in ('A system in motion', 'An overhead view of gravity at work',
                   'Build a system. Watch it move.', 'Orbital Observatory'):
        assert phrase not in joined


def test_catalog_stays_behind_add_body(window, qtapp):
    open_solar(window, qtapp)
    assert window.tabs.tabText(1) == 'Add body'
    assert window.tabs.currentIndex() == 0
    assert not window.catalog.isVisible()
    assert not window.catalog.body_combo.isVisible()
    window.tabs.setCurrentIndex(1)
    qtapp.processEvents()
    assert window.catalog.isVisible()
    assert window.catalog.body_combo.isVisible()
    window.tabs.setCurrentIndex(0)
    qtapp.processEvents()
    assert not window.catalog.isVisible()


def test_live_pause_resume_and_step_one_timestep(window, qtapp):
    open_solar(window, qtapp)
    start = window.prepared.system.r.copy()
    dt = window.prepared.system.dt
    window.run_button.click()
    assert window.running and window.run_button.text() == 'Pause'
    window.run_button.click()
    assert not window.running and window.run_button.text() == 'Resume'
    assert window.prepared.system.time == 0
    np.testing.assert_array_equal(window.prepared.system.r, start)
    window.last_tick = 0.
    window.tick()
    assert window.prepared.system.time == 0
    np.testing.assert_array_equal(window.prepared.system.r, start)
    window.run_button.click()
    assert window.running and window.run_button.text() == 'Pause'
    assert window.prepared.system.time == 0
    np.testing.assert_array_equal(window.prepared.system.r, start)
    window.step_button.click()
    assert not window.running and window.run_button.text() == 'Resume'
    assert window.prepared.system.time == pytest.approx(dt)
    window.step_button.click()
    assert not window.running
    assert window.prepared.system.time == pytest.approx(2*dt)


def test_camera_persists_between_live_frames(window, qtapp):
    open_solar(window, qtapp)
    window.on_scroll(SimpleNamespace(inaxes=window.ax, xdata=.2, ydata=-.1, step=1))
    limits = (tuple(window.ax.get_xlim()), tuple(window.ax.get_ylim()))
    window.run_button.click()
    window.advance_live(3)
    assert window.prepared.system.time > 0
    assert (tuple(window.ax.get_xlim()), tuple(window.ax.get_ylim())) == limits


def test_clicking_a_body_shows_physical_information(window, qtapp):
    open_solar(window, qtapp)
    index = window.prepared.body_ids.index('jupiter')
    pixel = window.ax.transData.transform(window.scene.positions[index])
    position = window.scene.positions[index]
    window.on_press(SimpleNamespace(inaxes=window.ax, button=1, xdata=position[0], ydata=position[1],
                                    x=pixel[0], y=pixel[1]))
    qtapp.processEvents()
    assert window.selected_id == 'jupiter'
    assert window.body_information.name.text() == 'Jupiter'
    assert window.body_information.isVisible()
    assert 'Mass:' in window.body_information.details.text()
    assert 'Radius:' in window.body_information.details.text()


def test_follow_centers_the_selection_until_disabled(window, qtapp):
    open_solar(window, qtapp)
    window.select_body('earth')
    window.ax.set_xlim(10, 12)
    window.ax.set_ylim(8, 10)
    window.toggle_follow()
    assert window.following and window.follow_button.text() == 'Stop following'
    index = window.prepared.body_ids.index('earth')
    center = window.scene.positions[index]
    width = np.ptp(window.ax.get_xlim())
    assert abs(np.mean(window.ax.get_xlim()) - center[0]) < 1e-6
    assert abs(np.mean(window.ax.get_ylim()) - center[1]) < 1e-6
    window.advance_live(1)
    center = window.scene.positions[index]
    assert abs(np.mean(window.ax.get_xlim()) - center[0]) < 1e-6
    assert np.ptp(window.ax.get_xlim()) == pytest.approx(width)
    window.toggle_follow()
    assert not window.following and window.follow_button.text() == 'Follow selected'
    limits = (tuple(window.ax.get_xlim()), tuple(window.ax.get_ylim()))
    window.advance_live(1)
    assert (tuple(window.ax.get_xlim()), tuple(window.ax.get_ylim())) == limits


def test_playback_stays_reachable_with_a_long_body_list(window, qtapp):
    window.open_experiment('asteroid-ring')
    qtapp.processEvents()
    assert window.body_list.count() > 20
    window.body_list.scrollToBottom()
    qtapp.processEvents()
    viewport = window.sidebar_scroll.viewport()
    center = window.run_button.mapTo(viewport, window.run_button.rect().center())
    assert viewport.rect().contains(center)
    assert window.run_button.isEnabled()
    assert window.sidebar.isAncestorOf(window.catalog)
    assert window.tabs.currentIndex() == 0


def _open_lunar_catalog(window, qtapp):
    open_solar(window, qtapp)
    window.select_body('earth')
    window.tabs.setCurrentIndex(1)
    window.catalog.type_combo.setCurrentText('Lunar')
    window.catalog.body_combo.setCurrentIndex(window.catalog.body_combo.findData('moon'))
    qtapp.processEvents()


def test_adding_a_catalog_moon_uses_an_explicit_parent_and_kilometer_distance(window, qtapp):
    from sidereel.data import AU_KM
    _open_lunar_catalog(window, qtapp)
    names = [window.catalog.body_combo.itemData(i) for i in range(window.catalog.body_combo.count())]
    assert {'moon', 'io', 'europa', 'ganymede', 'callisto', 'titan'} <= set(names)
    assert window.catalog.distance_box.isVisible()
    assert window.catalog.reference_label.text() == 'Parent planet'
    parents = [window.catalog.reference_combo.itemData(i) for i in range(window.catalog.reference_combo.count())]
    assert parents and 'sun' not in parents and None not in parents and 'earth' in parents
    assert window.catalog.reference_combo.currentData() == 'earth'
    assert 'kilometer' in window.catalog.note.text().lower()
    assert 'not' in window.catalog.note.text().lower() and 'star' in window.catalog.note.text().lower()

    before = setup_digest(window.setup)
    window.catalog.add_button.click()
    assert window.pending_body is None and setup_digest(window.setup) == before
    assert 'kilometer' in window.notice.text().lower()

    window.catalog.distance.setValue(384400)
    earth = window.prepared.body_ids.index('earth')
    earth_r = window.prepared.system.r[earth].copy()
    saved_r, saved_v = window.prepared.system.r.copy(), window.prepared.system.v.copy()
    window.catalog.add_button.click()
    assert window.pending_body is not None and window.pending_body['distance_km'] == 384400
    notice = window.notice.text()
    assert '384,400 km' in notice
    assert f'{earth_r[0]:.4g}' in notice and 'AU' in notice
    assert 'not' in notice.lower()

    direction = np.zeros(earth_r.shape[0])
    direction[:2] = (1.0, 0.5)
    window.place_at(earth_r+direction)
    moon = window.prepared.body_ids.index(window.selected_id)
    relative = window.prepared.system.r[moon]-window.prepared.system.r[earth]
    expected = direction/np.linalg.norm(direction)*384400/AU_KM
    np.testing.assert_allclose(relative, expected, rtol=0, atol=1e-12)
    assert window.prepared.reference_ids[moon] == 'earth'
    assert window.setup.bodies[-1].spec.kind == 'moon'
    assert np.linalg.norm(window.setup.bodies[-1].r) == pytest.approx(384400/AU_KM)
    np.testing.assert_array_equal(window.prepared.system.r[:-1], saved_r)
    np.testing.assert_array_equal(window.prepared.system.v[:-1], saved_v)
    assert window.prepared.system.time == 0
    text = window.context_label.text()
    assert 'Parent: Earth [earth]' in text
    assert 'Current separation:' in text and 'km' in text and 'AU' in text
    assert f'{earth_r[0]:.4g}' in text
    assert 'does not pin' in text


def test_invalid_moon_parent_or_distance_leaves_the_setup_unchanged(window, qtapp):
    from sidereel.data import CATALOG
    _open_lunar_catalog(window, qtapp)
    before = setup_digest(window.setup)
    window.begin_placement({'spec': CATALOG['moon'], 'reference_id': 'sun', 'circular': True,
                            'velocity': np.zeros(2), 'distance_km': 384400})
    assert window.pending_body is None
    assert 'planet' in window.notice.text().lower()
    assert setup_digest(window.setup) == before

    window.catalog.distance.setValue(100)
    window.catalog.add_button.click()
    earth = window.prepared.system.r[window.prepared.body_ids.index('earth')]
    nudge = np.zeros(earth.shape[0])
    nudge[0] = 1.
    window.place_at(earth+nudge)
    assert setup_digest(window.setup) == before
    assert 'overlap' in window.notice.text().lower()
    assert window.pending_body is not None


def test_authored_moon_velocity_and_parent_survive_an_edit(window, qtapp):
    window.open_experiment('earth-moon')
    qtapp.processEvents()
    window.select_body('moon')
    window.tabs.setCurrentIndex(2)
    note = window.properties.note.text()
    assert 'km' in note and 'not' in note.lower() and 'star' in note.lower()
    window.properties.name.setText('Custom satellite')
    window.properties.fields['mass'].setText('1e20')
    window.properties.fields['vx'].setText('4')
    window.properties.apply_button.click()
    from sidereel.data import SOLAR_KG
    moon = window.prepared.body_ids.index('moon')
    assert window.prepared.body_specs[moon].name == 'Custom satellite'
    assert window.prepared.body_specs[moon].kind == 'moon'
    assert window.prepared.reference_ids[moon] == 'earth'
    assert window.prepared.system.masses[moon]*SOLAR_KG == pytest.approx(1e20, rel=1e-6)
    relative = window.prepared.system.v[moon]-window.prepared.system.v[window.prepared.body_ids.index('earth')]
    from sidereel.desktop_panels import AUYR_TO_KMS
    assert relative[0]*AUYR_TO_KMS == pytest.approx(4)


def test_moon_separation_stays_current_while_running_paused_stepping_and_recorded(window, qtapp):
    window.open_experiment('earth-moon')
    qtapp.processEvents()
    window.select_body('moon')
    earth = window.prepared.body_ids.index('earth')
    moon = window.prepared.body_ids.index('moon')

    def separation_text_matches_world():
        distance = np.linalg.norm(window.prepared.system.r[moon]-window.prepared.system.r[earth])
        from sidereel.data import AU_KM
        text = window.context_label.text()
        assert f'Current separation: {distance*AU_KM:,.6g} km' in text
        assert f'({distance:.6g} AU)' in text
        assert 'Parent: Earth [earth]' in text
        return distance

    initial = window.prepared.system.r[moon]-window.prepared.system.r[earth]
    separation_text_matches_world()
    window.run_button.click()
    assert window.running and window.run_button.text() == 'Pause'
    window.advance_live(2)
    window.run_button.click()
    assert not window.running and window.run_button.text() == 'Resume'
    moved = window.prepared.system.r[moon]-window.prepared.system.r[earth]
    assert not np.allclose(moved, initial)
    assert window.prepared.reference_ids[moon] == 'earth'
    separation_text_matches_world()

    window.toggle_follow()
    width = np.ptp(window.ax.get_xlim())
    center = window.scene.positions[moon]
    assert abs(np.mean(window.ax.get_xlim())-center[0]) < 1e-6
    window.on_scroll(SimpleNamespace(inaxes=window.ax, xdata=center[0], ydata=center[1], step=1))
    assert np.ptp(window.ax.get_xlim()) < width
    window.step_button.click()
    assert not window.running
    center = window.scene.positions[moon]
    assert abs(np.mean(window.ax.get_xlim())-center[0]) < 1e-6
    assert abs(np.mean(window.ax.get_ylim())-center[1]) < 1e-6
    separation_text_matches_world()

    window.duration.setValue(window.prepared.system.dt*3)
    window.stride.setValue(1)
    window.start_calculation()
    for _ in range(20):
        if window.calculation is None or window.calculation.done:
            break
        window.tick()
    assert window.playback is not None and window.calculation.done
    separation_text_matches_world()
    window.step_button.click()
    assert window.prepared.system.time > window.playback.recording.frames[0].time
    separation_text_matches_world()
    center = window.scene.positions[moon]
    assert abs(np.mean(window.ax.get_xlim())-center[0]) < 1e-6


def test_missing_moon_parent_is_reported_without_a_substitute(window, qtapp):
    from dataclasses import replace
    window.open_experiment('earth-moon')
    qtapp.processEvents()
    window.select_body('moon')
    refs = list(window.prepared.reference_ids)
    refs[window.prepared.body_ids.index('moon')] = 'removed-parent'
    window.session.prepared = replace(window.prepared, reference_ids=tuple(refs))
    window.refresh_inspection()
    text = window.context_label.text()
    assert 'removed-parent' in text
    assert 'missing' in text.lower()
    assert 'Earth' not in text.split('Parent', 1)[-1]
