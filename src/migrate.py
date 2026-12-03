from mongo_store import get_db


def add_user_id_to_messages(db):
    updated = 0
    for conversation in db.conversations.find({}, {"user_id": 1}):
        result = db.messages.update_many(
            {"conversation_id": conversation["_id"], "user_id": {"$exists": False}},
            {"$set": {"user_id": conversation["user_id"]}},
        )
        updated += result.modified_count
    return updated


def convert_summarized_count(db):
    updated = 0
    for conversation in db.conversations.find({"summarized_count": {"$exists": True}}):
        count = conversation["summarized_count"]
        messages = list(
            db.messages.find({"conversation_id": conversation["_id"]}, {"_id": 1})
            .sort([("created_at", 1), ("_id", 1)])
        )
        changes = {"$unset": {"summarized_count": ""}}
        if 0 < count <= len(messages):
            changes["$set"] = {"summarized_upto_message_id": messages[count - 1]["_id"]}
        db.conversations.update_one({"_id": conversation["_id"]}, changes)
        updated += 1
    return updated


def add_empty_titles(db):
    return db.conversations.update_many({"title": {"$exists": False}}, {"$set": {"title": ""}}).modified_count


def main():
    db = get_db()
    print("messages given a user_id:", add_user_id_to_messages(db))
    print("summaries converted to summarized_upto_message_id:", convert_summarized_count(db))
    print("conversations given an empty title:", add_empty_titles(db))

if __name__ == "__main__":
    main()
