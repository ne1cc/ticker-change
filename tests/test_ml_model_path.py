"""MODEL_PATH must be overridable via env var, the same way db.py's DB_PATH is.

The app directory inside the container is replaced on every deploy, so the
Lightsail host points MODEL_PATH at /data/model.pkl, the mounted volume that
also holds the database.
"""
import importlib
import os
import unittest

import ml


class TestModelPathIsConfigurable(unittest.TestCase):
    def tearDown(self):
        os.environ.pop("MODEL_PATH", None)
        importlib.reload(ml)

    def test_env_var_overrides_the_default_path(self):
        os.environ["MODEL_PATH"] = "/data/model.pkl"
        importlib.reload(ml)
        self.assertEqual("/data/model.pkl", ml.MODEL_PATH)

    def test_default_path_is_local_to_the_app_directory_without_the_env_var(self):
        os.environ.pop("MODEL_PATH", None)
        importlib.reload(ml)
        self.assertTrue(ml.MODEL_PATH.endswith("model.pkl"))
        self.assertIn(os.path.dirname(os.path.abspath(ml.__file__)), ml.MODEL_PATH)


if __name__ == "__main__":
    unittest.main()
