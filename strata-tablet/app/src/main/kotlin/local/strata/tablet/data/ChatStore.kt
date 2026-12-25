package local.strata.tablet.data

import android.content.ContentValues
import android.content.Context
import android.database.Cursor
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper

data class Conversation(val id: Long, val title: String, val updated: Long)

data class Message(
    /** Unique over all conversations and growing: the engine remembers the exact tokens of an answer under it. */
    val id: Long,
    val conversation: Long,
    val fromUser: Boolean,
    val text: String,
    val thinking: String = "",
    /** A line about speed and size for finished answers. */
    val note: String = "",
    /** Why an answer is incomplete, empty if it is not. */
    val problem: String = "",
)

/** Conversations in a small SQLite database.  Call it off the main thread. */
class ChatStore(context: Context, name: String? = "chats.db") {
    private val helper = object : SQLiteOpenHelper(context, name, null, 1) {
        override fun onConfigure(db: SQLiteDatabase) = db.setForeignKeyConstraintsEnabled(true)

        override fun onCreate(db: SQLiteDatabase) {
            db.execSQL("CREATE TABLE conversation (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, updated INTEGER NOT NULL)")
            db.execSQL(
                "CREATE TABLE message (id INTEGER PRIMARY KEY AUTOINCREMENT, conversation INTEGER NOT NULL REFERENCES conversation(id) ON DELETE CASCADE, " +
                    "user INTEGER NOT NULL, text TEXT NOT NULL, thinking TEXT NOT NULL, note TEXT NOT NULL, problem TEXT NOT NULL)",
            )
            db.execSQL("CREATE INDEX message_conversation ON message(conversation, id)")
        }

        override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) = Unit
    }
    private val db get() = helper.writableDatabase

    private fun <T> query(sql: String, vararg args: Any, row: (Cursor) -> T): List<T> =
        db.rawQuery(sql, args.map { it.toString() }.toTypedArray()).use { c -> buildList { while (c.moveToNext()) add(row(c)) } }

    fun conversations(): List<Conversation> = query("SELECT id, title, updated FROM conversation ORDER BY updated DESC, id DESC") { Conversation(it.getLong(0), it.getString(1), it.getLong(2)) }

    fun messages(conversation: Long): List<Message> =
        query("SELECT id, user, text, thinking, note, problem FROM message WHERE conversation = ? ORDER BY id", conversation) {
            Message(it.getLong(0), conversation, it.getInt(1) != 0, it.getString(2), it.getString(3), it.getString(4), it.getString(5))
        }

    fun newConversation(title: String, now: Long = System.currentTimeMillis()): Conversation {
        val id = db.insertOrThrow("conversation", null, ContentValues().apply {
            put("title", title)
            put("updated", now)
        })
        return Conversation(id, title, now)
    }

    fun rename(conversation: Long, title: String) {
        db.update("conversation", ContentValues().apply { put("title", title) }, "id = ?", arrayOf(conversation.toString()))
    }

    fun delete(conversation: Long) {
        db.delete("conversation", "id = ?", arrayOf(conversation.toString()))
    }

    fun deleteAll() {
        db.delete("conversation", null, null)
    }

    fun add(conversation: Long, fromUser: Boolean, text: String, now: Long = System.currentTimeMillis()): Message {
        val id = db.insertOrThrow("message", null, values(text, "", "", "").apply {
            put("conversation", conversation)
            put("user", if (fromUser) 1 else 0)
        })
        db.update("conversation", ContentValues().apply { put("updated", now) }, "id = ?", arrayOf(conversation.toString()))
        return Message(id, conversation, fromUser, text)
    }

    fun save(m: Message) {
        db.update("message", values(m.text, m.thinking, m.note, m.problem), "id = ?", arrayOf(m.id.toString()))
    }

    /** Deletes this message and everything after it in its conversation. */
    fun deleteFrom(m: Message) {
        db.delete("message", "conversation = ? AND id >= ?", arrayOf(m.conversation.toString(), m.id.toString()))
    }

    private fun values(text: String, thinking: String, note: String, problem: String) = ContentValues().apply {
        put("text", text)
        put("thinking", thinking)
        put("note", note)
        put("problem", problem)
    }

    fun close() = helper.close()
}
