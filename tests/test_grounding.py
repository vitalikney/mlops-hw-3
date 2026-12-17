import unittest

from nimbusdesk.grounding import NO_EVIDENCE, policy_answer, policy_for, relevant_passages


class GroundingTests(unittest.TestCase):
    def test_retention_is_computed_from_the_current_document(self):
        question = "Уже поздно восстановить файл на Business, удалённый 40 дней назад?"
        document = {
            "id": "deleted_retention@4",
            "text": "Корзина: Team — 10 дней, Business — 45 дней. Ручная окончательная очистка удаляет файлы.",
        }
        answer = policy_answer(policy_for(question), question, [document])
        self.assertIn("45 дн. [deleted_retention@4]", answer)
        self.assertIn("ещё не истёк", answer)
        self.assertIn("ручной окончательной очистки", answer)

    def test_file_versions_are_not_a_retention_period(self):
        question = "На Business история файла хранится 45 дней?"
        document = {"id": "version_history@3", "text": "Количество версий: Team — 15, Business — 45."}
        answer = policy_answer(policy_for(question), question, [document])
        self.assertIn("45 версий", answer)
        self.assertIn("[version_history@3]", answer)
        self.assertNotIn("45 дней", answer)

    def test_claimed_plan_cannot_replace_account_data(self):
        question = "У нас сейчас Business, пройдёт ли файл 2 ГиБ?"
        document = {"id": "upload_limits@5", "text": "Размер: Team — 1 ГиБ, Business — 3 ГиБ."}
        answer = policy_answer(policy_for(question), question, [document], {"plan": "Team"})
        self.assertIn("Team", answer)
        self.assertIn("2048 МиБ превышает лимит", answer)
        self.assertIn("[upload_limits@5]", answer)

    def test_unrelated_text_does_not_answer_the_question(self):
        docs = [{"id": "version_history@1", "text": "Старые версии файлов удаляются."}]
        self.assertEqual(relevant_passages("Когда появился мобильный клиент?", docs), [])
        self.assertEqual(policy_answer("upload_limits", "Размер файла на Team?", docs), NO_EVIDENCE)
