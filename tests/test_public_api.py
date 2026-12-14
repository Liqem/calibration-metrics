import inspect

import calibration_metrics


def test_everything_in_all_can_be_imported():
    for name in calibration_metrics.__all__:
        assert hasattr(calibration_metrics, name), name


def test_version_comes_from_the_package_metadata():
    assert calibration_metrics.__version__ == "0.1.0"


def test_every_public_function_and_class_has_a_docstring():
    for name in calibration_metrics.__all__:
        obj = getattr(calibration_metrics, name)
        if inspect.isfunction(obj) or inspect.isclass(obj):
            assert obj.__doc__, name
