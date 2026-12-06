import unittest
from pathlib import Path

import pandas as pd

import lda
import preprocessing
import run_analysis


class AnalysisSmokeTest(unittest.TestCase):
    def test_sample_articles_produce_topic_distributions(self):
        sample = Path(__file__).resolve().parent / "input" / "data.xlsx"
        articles = pd.read_excel(sample, usecols=["article"], nrows=4)["article"]
        tokens = preprocessing.extract_noun_from_each_article(articles)
        self.assertEqual(len(tokens), 4)

        corpus, dictionary = lda.get_corpus_and_dictionary(tokens, save_path=None)
        self.assertTrue(all(corpus))
        model = lda.LdaModel(corpus=corpus, id2word=dictionary, num_topics=2, passes=2, random_state=1)
        distribution = lda.get_topic_distribution_for_each_doc(model, corpus)
        self.assertEqual(len(distribution), len(articles))
        self.assertTrue(distribution["dominant topic weight"].between(0, 1).all())
        self.assertTrue(callable(run_analysis.run_analysis))
