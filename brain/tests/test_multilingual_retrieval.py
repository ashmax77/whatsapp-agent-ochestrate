import unittest
from unittest.mock import patch

from app.rag.query_translate import translate_search_query
from tests.helpers import TempIndex


class TestQueryTranslation(unittest.TestCase):
    def test_english_query_is_unchanged(self):
        self.assertEqual(
            translate_search_query("What is on the Margherita pizza?"),
            "What is on the Margherita pizza?",
        )

    def test_singlish_close_time_becomes_english(self):
        rewritten = translate_search_query("Kandy branch eka keeyatada close wenne?")
        self.assertIn("kandy", rewritten.lower())
        self.assertIn("close", rewritten.lower())
        self.assertNotIn("keeyatada", rewritten.lower())

    def test_sinhala_margherita_question_becomes_english(self):
        rewritten = translate_search_query("මාර්ගරිටා පීසා එකේ මොනවද තියෙන්නේ?")
        self.assertIn("margherita", rewritten.lower())
        self.assertNotRegex(rewritten, r"[\u0D80-\u0DFF]")

    def test_tamil_kandy_close_question_becomes_english(self):
        rewritten = translate_search_query("கண்டி கிளை எத்தனை மணிக்கு மூடும்?")
        self.assertIn("kandy", rewritten.lower())
        self.assertIn("close", rewritten.lower())
        self.assertNotRegex(rewritten, r"[\u0B80-\u0BFF]")

    def test_mixed_margherita_toppings_question_becomes_english(self):
        rewritten = translate_search_query("Margherita margerita pizza toppings monawada?")
        self.assertEqual(rewritten, "What are the toppings of Margherita pizza?")
        self.assertNotIn("monawada", rewritten.lower())

    def test_llm_translates_when_glossary_leaves_sinhala(self):
        with patch.dict("os.environ", {"HF_HUB_OFFLINE": "0"}), patch(
            "app.rag.query_translate._llm_translate",
            return_value="What is the opening time of the Kandy branch?",
        ) as mocked:
            rewritten = translate_search_query("නුවර අලුත් ප්‍රශ්නයක්")
        mocked.assert_called_once()
        self.assertEqual(rewritten, "What is the opening time of the Kandy branch?")


class TestBranchAndRefusalRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = TempIndex()
        cls.retriever = cls.index.retriever()

    @classmethod
    def tearDownClass(cls):
        cls.index.cleanup()

    def test_customer_branch_close_time_prefers_that_outlet(self):
        hits = self.retriever.retrieve("What time do you close?", branch_id="kandy")
        self.assertTrue(hits)
        self.assertEqual(hits[0].id, "branches/kandy#opening-hours")

    def test_hyphenated_colombo_branch_id_matches_index(self):
        hits = self.retriever.retrieve("Do you have parking?", branch_id="colombo-07")
        self.assertTrue(hits)
        self.assertEqual(hits[0].id, "branches/colombo-07#address-and-location")

    def test_sinhala_off_topic_question_returns_no_hits(self):
        self.assertEqual(self.retriever.retrieve("ප්‍රංශයේ අගනුවර කුමක්ද?"), [])

    def test_tamil_off_topic_question_returns_no_hits(self):
        self.assertEqual(self.retriever.retrieve("பிரான்ஸின் தலைநகரம் என்ன?"), [])

    def test_sinhala_margherita_question_finds_menu_chunk(self):
        hits = self.retriever.retrieve("මාර්ගරිටා පීසා එකේ මොනවද තියෙන්නේ?")
        self.assertTrue(hits)
        self.assertEqual(hits[0].id, "menu/pizzas#margherita")

    def test_session_branch_location_returns_that_outlet_address(self):
        hits = self.retriever.retrieve("Where is the outlet?", branch_id="nugegoda")
        self.assertTrue(hits)
        self.assertEqual(hits[0].id, "branches/nugegoda#address-and-location")

    def test_cancel_question_returns_how_to_cancel_first(self):
        hits = self.retriever.retrieve("How do I cancel my order after placing it?")
        self.assertTrue(hits)
        self.assertEqual(hits[0].id, "policies/cancellation#how-to-cancel")
        hit_ids = {hit.id for hit in hits}
        self.assertIn("policies/cancellation#before-baking", hit_ids)
        self.assertIn("faq/general-faq#can-i-change-or-cancel-my-order", hit_ids)

    def test_named_pizza_toppings_question_returns_that_pizza(self):
        hits = self.retriever.retrieve("What are the toppings of Margherita pizza?")
        self.assertTrue(hits)
        self.assertEqual(hits[0].id, "menu/pizzas#margherita")
