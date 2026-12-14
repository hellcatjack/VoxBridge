import unittest

import numpy as np

from guarded import GuardedASR, align_case, near_term, reconcile, repeated_terms, verified_change


class ReconcileTests(unittest.TestCase):
    def test_single_spelling_repair_cannot_move_boundary_or_undo_verification(self):
        live = "They saw Lumon, during the opening service this morning."
        review = "They saw Lumen. During the opening service this morning."
        merged, reason = reconcile([live]*4, review)
        self.assertEqual(reason, "spelling_only")
        self.assertEqual(merged, live.replace("Lumon", "Lumen"))
        self.assertEqual(reconcile([merged]*4, live, "Lumen")[0], merged)

    def test_term_evidence_does_not_insert_an_unspoken_word(self):
        terms = repeated_terms("Lumen. Lumen! Lumen. Lantern. Lantern.")
        self.assertEqual(terms, ("Lumen",))
        self.assertIsNone(near_term("We saw a Lumonary here.", terms))
        self.assertIsNone(near_term("", terms))
        live = "They saw Lumon again."
        check = near_term(live, terms)
        self.assertEqual(verified_change(live, check, "Lumen"), live)
        self.assertEqual(verified_change(live, check, live), live)
        self.assertEqual(verified_change(live, check, "They saw Lumen again. More speech."),
                         "They saw Lumen again.")

    def test_single_term_verification_requires_shared_audio(self):
        for supplied in ("", "explicit hint"):
            engine = GuardedASR(Scripted("Lumen Lumen Lumen", "They saw Lumon again.",
                                          "They saw Lumen again."), None,
                                overlap_sec=.4, hard_cut_sec=.6)
            a = engine.init_streaming_state(language="English")
            engine.streaming_transcribe(np.ones(9600), a)
            b = engine.init_streaming_state(language="English", context=supplied)
            b.audio_accum = a.audio_accum[-6400:].copy()
            engine.streaming_transcribe(np.ones(9600), b)
            self.assertEqual(b.text, "They saw Lumon again." if supplied else "They saw Lumen again.")

    def test_protects_local_change_and_recovers_tail(self):
        old = "Please ask Dr. Howe about the evening meeting at the library."
        review = "Please ask Dr. Hove about the evening meeting at the library today."
        merged, reason = reconcile([old, old, old], review)
        self.assertEqual(reason, "protected_prefix")
        self.assertEqual(merged, old[:-1] + " today.")

    def test_restores_old_boundary_only_when_stable(self):
        old = "Tomorrow we visit the house, then head to the market before noon."
        new = "Tomorrow we visit the house. Then head to the market before noon."
        self.assertEqual(reconcile([old]*3, new)[0], new)
        self.assertEqual(reconcile([old]*2, new)[1], "insufficient_evidence")

    def test_novel_words_are_not_dropped(self):
        old = "Earlier we heard the choir perform in the restored theater downtown."
        for updated in (old.replace("the choir", "the guest choir"),
                        old.replace("heard", "heard heard"), old + " Another line."):
            self.assertEqual(reconcile([old]*3, updated)[0], updated)

    def test_never_strip_repetition_by_text_alone(self):
        old = "They walk down to the station. They walk down to the station."
        self.assertEqual(reconcile([old]*3, old)[0], old)
        self.assertEqual(align_case(old, "Station."), "Station.")
        self.assertEqual(align_case(old, "The station. The station."), "the station. The station.")
        self.assertEqual(align_case("A long destination", "Nation first."), "Nation first.")

    def test_unrelated_review_deferred_to_backend(self):
        live = "Exercise alpha, epsilon, delta and omega."
        new = "This output is unrelated to that hypothesis."
        self.assertEqual(reconcile([live]*3, new)[0], new)


class Scripted:
    def __init__(self, *responses):
        self.responses = iter(responses)

    def infer(self, *args):
        return "English", next(self.responses)


class StreamTests(unittest.TestCase):
    def test_optional_term_check_failure_does_not_discard_or_retry_draft(self):
        class FailCheck(Scripted):
            attempts = 0

            def infer(self, sid, *args):
                if not sid:
                    self.attempts += 1
                    raise EOFError()
                return super().infer(sid, *args)

        worker = FailCheck("Lumen Lumen Lumen", "They saw Lumon again.",
                           "They saw Lumon again. Later.")
        engine = GuardedASR(worker, None, overlap_sec=.4, hard_cut_sec=.6)
        first = engine.init_streaming_state(language="English")
        engine.streaming_transcribe(np.ones(9600), first)
        second = engine.init_streaming_state(language="English")
        second.audio_accum = first.audio_accum[-6400:].copy()
        engine.streaming_transcribe(np.ones(19200), second)
        self.assertEqual(worker.attempts, 1)
        self.assertEqual(list(second.drafts), ["They saw Lumon again.", "They saw Lumon again. Later."])

    def test_idle_buffer_events_do_not_count_as_new_checks(self):
        from replay import Probe

        engine = Probe(GuardedASR(
            Scripted("Lumen Lumen Lumen", "They saw Lumon again.", "They saw Lumen again."),
            None, overlap_sec=.4, hard_cut_sec=.6,
        ))
        a = engine.init_streaming_state(language="English")
        engine.streaming_transcribe(np.ones(9600), a)
        b = engine.init_streaming_state(language="English")
        b.audio_accum = a.audio_accum[-6400:].copy()
        engine.streaming_transcribe(np.ones(9600), b)
        engine.streaming_transcribe(np.ones(100), b)
        self.assertEqual(len([c for c in engine.calls if "term_check" in c]), 1)
        self.assertEqual([c.get("adjustment") for c in engine.calls], [None, "term", None])

    def test_only_match_identical_pcm_and_language(self):
        text = "Please ask Dr. Howe about the evening meeting at the library."
        review = text.replace("Howe", "Hove")
        engine = GuardedASR(Scripted(text, text, text, review, review, review, review),
                            None, overlap_sec=.4, hard_cut_sec=45)
        state = engine.init_streaming_state(language="English", context="Howe")
        pcm = np.ones(28800, np.float32)
        engine.streaming_transcribe(pcm, state)
        for wave, language, context, expected in [
            (pcm.copy(), "English", "Howe", text),
            (-pcm, "English", "Howe", review),
            (pcm, "English", "", review),
            (pcm, "Chinese", "Howe", review),
        ]:
            out = engine.transcribe(audio=[(wave, 16000)], context=context, language=language)
            self.assertEqual(out[0].text, expected)

    def test_case_restoration_requires_shared_audio_at_rotation(self):
        for match in (True, False):
            engine = GuardedASR(Scripted("A line along the road.", "Along the road."),
                                None, overlap_sec=.4, hard_cut_sec=.6)
            a = engine.init_streaming_state(language="English")
            engine.streaming_transcribe(np.ones(9600), a)
            b = engine.init_streaming_state(language="English")
            b.audio_accum = a.audio_accum[-6400:].copy() * (1 if match else -1)
            engine.streaming_transcribe(np.ones(9600), b)
            self.assertEqual(b.text, "along the road." if match else "Along the road.")


if __name__ == "__main__":
    unittest.main()
