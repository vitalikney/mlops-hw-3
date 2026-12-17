import unittest

from nimbusdesk.database import connect
from nimbusdesk.dialogues import (
    DialogueBusy,
    DialogueNotFound,
    ServerBusy,
    TurnConflict,
    TurnReplay,
    create_dialogue,
    finish_turn,
    get_turns,
    start_turn,
)
from nimbusdesk.domain import Identity

ALICE = Identity(user_id="alice", tenant_id="aurora", role="user")
OLGA = Identity(user_id="olga", tenant_id="aurora", role="operator")


class DialogueStorageTest(unittest.TestCase):
    def setUp(self):
        self.dialogue = create_dialogue(ALICE)
        self.addCleanup(self.remove_test_dialogue)

    def remove_test_dialogue(self):
        with connect() as connection:
            connection.execute("DELETE FROM assistant.turns WHERE dialogue_id = %s", (self.dialogue,))
            connection.execute("DELETE FROM assistant.dialogues WHERE dialogue_id = %s", (self.dialogue,))

    def start(self, question, identity=ALICE, *, key=None):
        return start_turn(self.dialogue, identity, question, "test", 60, 4, idempotency_key=key)

    def test_history_keeps_only_completed_answers_as_context(self):
        first, history = self.start("Какой у нас тариф?")
        self.assertEqual(history, [])
        finish_turn(first, "completed", "Team")
        second, history = self.start("А есть сбой?")
        self.assertEqual(history, [{"question": "Какой у нас тариф?", "answer": "Team"}])
        finish_turn(second, "cancelled", "Частичный ответ")
        _, history = self.start("Проверишь снова?")
        self.assertEqual(len(history), 1)
        turns = get_turns(self.dialogue, ALICE)
        self.assertEqual([row["state"] for row in turns], ["completed", "cancelled", "running"])
        self.assertIsNone(turns[1]["answer"])

    def test_owner_and_busy_dialogue(self):
        with self.assertRaises(DialogueNotFound):
            get_turns(self.dialogue, OLGA)
        with self.assertRaises(DialogueNotFound):
            self.start("Чужой диалог", OLGA)
        self.start("Первая реплика")
        with self.assertRaises(DialogueBusy):
            self.start("Вторая реплика")

    def test_answer_based_on_memory_is_kept_out_of_future_model_context(self):
        first, _ = self.start("Какую заметку я сохранил?")
        finish_turn(first, "completed", "Факт из памяти", used_memory=True)
        _, history = self.start("Теперь другой вопрос")
        self.assertEqual(history, [])
        self.assertEqual(get_turns(self.dialogue, ALICE)[0]["answer"], "Факт из памяти")

    def test_expired_request_releases_dialogue(self):
        previous, _ = self.start("Оборванный запрос")
        with connect() as connection:
            connection.execute(
                """UPDATE assistant.turns SET expires_at = now() - interval '1 second'
                   WHERE request_id = %s""",
                (previous,),
            )
        following, _ = self.start("Новый запрос")
        self.assertNotEqual(previous, following)
        self.assertFalse(finish_turn(previous, "completed", "Запоздавший ответ"))
        self.assertEqual([row["state"] for row in get_turns(self.dialogue, ALICE)], ["failed", "running"])

    def test_idempotency_replays_only_the_same_completed_request(self):
        first, _ = self.start("Какой у нас тариф?", key="account-1")
        with self.assertRaises(DialogueBusy):
            self.start("Какой у нас тариф?", key="account-1")
        finish_turn(first, "completed", "Team")
        with self.assertRaises(TurnReplay) as replay:
            self.start("Какой у нас тариф?", key="account-1")
        self.assertEqual(replay.exception.turn["request_id"], first)
        self.assertEqual(replay.exception.turn["answer"], "Team")
        with self.assertRaises(TurnConflict):
            self.start("Есть сбой?", key="account-1")
        self.assertEqual(len(get_turns(self.dialogue, ALICE)), 1)

    def test_interrupted_request_requires_new_key(self):
        first, _ = self.start("Какой у нас тариф?", key="interrupted-1")
        finish_turn(first, "failed", "Частичный ответ")
        with self.assertRaises(TurnConflict):
            self.start("Какой у нас тариф?", key="interrupted-1")
        fresh, history = self.start("Какой у нас тариф?", key="interrupted-2")
        self.assertNotEqual(fresh, first)
        self.assertEqual(history, [])

    def test_admission_limit_applies_across_dialogues(self):
        second = create_dialogue(ALICE)
        try:
            active, _ = self.start("Первый запрос")
            with self.assertRaises(ServerBusy):
                start_turn(second, ALICE, "Второй запрос", "test", 60, 4, parallel_limit=1)
            finish_turn(active, "completed", "Готово")
            request, _ = start_turn(second, ALICE, "Второй запрос", "test", 60, 4, parallel_limit=1)
            finish_turn(request, "completed", "Готово")
        finally:
            with connect() as connection:
                connection.execute("DELETE FROM assistant.turns WHERE dialogue_id = %s", (second,))
                connection.execute("DELETE FROM assistant.dialogues WHERE dialogue_id = %s", (second,))


if __name__ == "__main__":
    unittest.main(verbosity=2)
