import pytest
from agents.templates.hypothesis_agent.object_tracker import (
    ObjectTracker,
    TrackedObject,
    ObjectDiff,
)


class TestDetectObjects:
    def test_single_object(self):
        grid = [
            [0, 0, 0, 0],
            [0, 2, 2, 0],
            [0, 2, 0, 0],
            [0, 0, 0, 0],
        ]
        tracker = ObjectTracker()
        objects = tracker.detect_objects(grid)
        assert len(objects) == 1
        assert objects[0].color == 2
        assert set(objects[0].cells) == {(1, 1), (1, 2), (2, 1)}

    def test_multiple_objects_different_colors(self):
        grid = [
            [1, 0, 2],
            [0, 0, 0],
            [3, 0, 0],
        ]
        tracker = ObjectTracker()
        objects = tracker.detect_objects(grid)
        assert len(objects) == 3
        colors = {obj.color for obj in objects}
        assert colors == {1, 2, 3}

    def test_two_objects_same_color_not_connected(self):
        grid = [
            [1, 0, 1],
            [0, 0, 0],
            [0, 0, 0],
        ]
        tracker = ObjectTracker()
        objects = tracker.detect_objects(grid)
        assert len(objects) == 2
        assert all(obj.color == 1 for obj in objects)

    def test_empty_grid(self):
        grid = [[0, 0], [0, 0]]
        tracker = ObjectTracker()
        objects = tracker.detect_objects(grid)
        assert objects == []

    def test_shape_signature(self):
        grid = [
            [0, 0, 0, 0],
            [0, 5, 5, 0],
            [0, 5, 0, 0],
            [0, 0, 0, 0],
        ]
        tracker = ObjectTracker()
        objects = tracker.detect_objects(grid)
        assert len(objects) == 1
        assert objects[0].shape_signature == frozenset({(0, 0), (0, 1), (1, 0)})

    def test_bounding_box(self):
        grid = [
            [0, 0, 0],
            [0, 3, 3],
            [0, 0, 3],
        ]
        tracker = ObjectTracker()
        objects = tracker.detect_objects(grid)
        obj = objects[0]
        assert obj.bounding_box == (1, 1, 2, 2)


class TestObjectPersistence:
    def test_same_object_moved(self):
        tracker = ObjectTracker()
        frame1 = [
            [0, 0, 0],
            [2, 2, 0],
            [0, 0, 0],
        ]
        frame2 = [
            [0, 0, 0],
            [0, 2, 2],
            [0, 0, 0],
        ]
        tracker.update(frame1)
        diff = tracker.update(frame2)
        assert len(tracker.current_objects) == 1
        assert diff.moved[0].object_id == tracker.current_objects[0].object_id

    def test_new_object_appears(self):
        tracker = ObjectTracker()
        frame1 = [[0, 0], [0, 0]]
        frame2 = [[1, 0], [0, 0]]
        tracker.update(frame1)
        diff = tracker.update(frame2)
        assert len(diff.appeared) == 1
        assert diff.appeared[0].color == 1

    def test_object_disappears(self):
        tracker = ObjectTracker()
        frame1 = [[1, 0], [0, 0]]
        frame2 = [[0, 0], [0, 0]]
        tracker.update(frame1)
        diff = tracker.update(frame2)
        assert len(diff.disappeared) == 1

    def test_stationary_object(self):
        tracker = ObjectTracker()
        frame1 = [[0, 1], [0, 0]]
        frame2 = [[0, 1], [0, 0]]
        tracker.update(frame1)
        diff = tracker.update(frame2)
        assert len(diff.stationary) == 1
        assert diff.moved == []


class TestFormatDiff:
    def test_format_includes_movement(self):
        tracker = ObjectTracker()
        frame1 = [
            [2, 2, 0],
            [0, 0, 0],
            [0, 0, 0],
        ]
        frame2 = [
            [0, 0, 0],
            [2, 2, 0],
            [0, 0, 0],
        ]
        tracker.update(frame1)
        diff = tracker.update(frame2)
        text = diff.format_for_llm()
        assert "moved" in text.lower()
        assert "down" in text.lower() or "1" in text
