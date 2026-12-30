"""Offline API input validation independent of pickled models and Gradio."""
import unittest
from pydantic import ValidationError
from prediction_schema import PassengerInput


class PassengerInputTests(unittest.TestCase):
    def test_defaults_and_blank_cabin(self):
        parsed = PassengerInput(Sex=" Female ", Cabin=" ")
        self.assertEqual(parsed.Sex, "female")
        self.assertIsNone(parsed.Cabin)
        self.assertEqual(parsed.Pclass, 3)

    def test_invalid_inputs(self):
        for payload in [{"Sex": "other"}, {"Sex": "male", "Age": 120},
                        {"Sex": "male", "Fare": -1}, {"Sex": "male", "Fare": 601},
                        {"Sex": "male", "SibSp": 2.5}, {"Sex": "male", "Pclass": 4},
                        {"Sex": "male", "Embarked": "unknown"}, {}]:
            with self.subTest(payload=payload), self.assertRaises(ValidationError):
                PassengerInput.model_validate(payload)
