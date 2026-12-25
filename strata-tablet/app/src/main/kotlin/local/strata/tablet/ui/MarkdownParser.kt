package local.strata.tablet.ui

/** The parts of Markdown that language models use.  Text that is still being written is parsed again and again, so nothing here may fail. */
sealed interface Block {
    data class Heading(val level: Int, val text: String) : Block
    data class Paragraph(val text: String) : Block
    data class Item(val depth: Int, val marker: String, val text: String) : Block
    data class Quote(val text: String) : Block
    data class Code(val language: String, val text: String) : Block
    data class Table(val rows: List<List<String>>) : Block
    data object Rule : Block
}

/** A run of text with one style. */
data class Span(val text: String, val bold: Boolean = false, val italic: Boolean = false, val code: Boolean = false, val strike: Boolean = false, val link: String? = null)

object MarkdownParser {
    private val heading = Regex("^ {0,3}(#{1,6})\\s+(.*?)\\s*#*\\s*$")
    private val rule = Regex("^ {0,3}([-*_])(\\s*\\1){2,}\\s*$")
    private val bullet = Regex("^(\\s*)([-*+•])\\s+(.*)$")
    private val number = Regex("^(\\s*)(\\d{1,9}[.)])\\s+(.*)$")
    private val fence = Regex("^(\\s*)(`{3,}|~{3,})\\s*([^`]*)$")
    private val tableRule = Regex("^\\s*\\|?\\s*:?-+:?\\s*(\\|\\s*:?-+:?\\s*)*\\|?\\s*$")

    fun blocks(source: String): List<Block> {
        val lines = source.replace("\r\n", "\n").replace('\r', '\n').split('\n')
        val out = mutableListOf<Block>()
        val paragraph = StringBuilder()
        fun flush() {
            if (paragraph.isNotBlank()) out += Block.Paragraph(paragraph.toString().trim('\n'))
            paragraph.clear()
        }
        var i = 0
        while (i < lines.size) {
            val line = lines[i]
            val f = fence.find(line)
            if (f != null) {
                flush()
                val mark = f.groupValues[2]
                val indent = f.groupValues[1].length
                val body = mutableListOf<String>()
                i++
                while (i < lines.size) {
                    val t = lines[i].trim()
                    if (t.startsWith(mark) && t.all { it == mark[0] }) break
                    body += lines[i].let { l -> l.drop(minOf(indent, l.length - l.trimStart(' ').length)) }
                    i++
                }
                i++
                out += Block.Code(f.groupValues[3].trim(), body.joinToString("\n"))
                continue
            }
            if (line.isBlank()) {
                flush()
                i++
                continue
            }
            val h = heading.find(line)
            if (h != null) {
                flush()
                out += Block.Heading(h.groupValues[1].length, h.groupValues[2])
                i++
                continue
            }
            if (rule.matches(line)) {
                flush()
                out += Block.Rule
                i++
                continue
            }
            if (line.contains('|') && i + 1 < lines.size && lines[i + 1].contains('-') && lines[i + 1].contains('|') && tableRule.matches(lines[i + 1])) {
                flush()
                val rows = mutableListOf(cells(line))
                i += 2
                while (i < lines.size && lines[i].contains('|') && lines[i].isNotBlank()) rows += cells(lines[i++])
                val columns = rows.maxOf { it.size }
                out += Block.Table(rows.map { r -> r + List(columns - r.size) { "" } })
                continue
            }
            val item = bullet.find(line) ?: number.find(line)
            if (item != null) {
                flush()
                val indent = item.groupValues[1].replace("\t", "    ").length
                val marker = item.groupValues[2].let { if (it.length == 1) "•" else it }
                val text = StringBuilder(item.groupValues[3])
                i++
                // lines that belong to the item without a marker of their own
                while (i < lines.size && lines[i].isNotBlank() && starts(lines[i]).not() && (lines[i].startsWith(" ") || lines[i].startsWith("\t"))) text.append('\n').append(lines[i++].trim())
                out += Block.Item(minOf(indent / 2, 6), marker, text.toString())
                continue
            }
            if (line.trimStart().startsWith(">")) {
                flush()
                val text = StringBuilder()
                while (i < lines.size && lines[i].trimStart().startsWith(">")) {
                    if (text.isNotEmpty()) text.append('\n')
                    text.append(lines[i++].trimStart().removePrefix(">").removePrefix(" "))
                }
                out += Block.Quote(text.toString())
                continue
            }
            if (paragraph.isNotEmpty()) paragraph.append('\n')
            paragraph.append(line)
            i++
        }
        flush()
        return out
    }

    private fun starts(line: String) = fence.matches(line) || bullet.matches(line) || number.matches(line) || heading.matches(line) || line.trimStart().startsWith(">")

    private fun cells(line: String): List<String> {
        val t = line.trim().removePrefix("|").removeSuffix("|")
        val out = mutableListOf<String>()
        val cell = StringBuilder()
        var code = false
        var k = 0
        while (k < t.length) {
            val c = t[k]
            when {
                c == '\\' && k + 1 < t.length && t[k + 1] == '|' -> { cell.append('|'); k++ }
                c == '`' -> { code = !code; cell.append(c) }
                c == '|' && !code -> { out += cell.toString().trim(); cell.clear() }
                else -> cell.append(c)
            }
            k++
        }
        out += cell.toString().trim()
        return out
    }

    /** Bold, italic, strikethrough, `code` and links.  Marks without a partner stay as they are. */
    fun spans(text: String): List<Span> {
        val out = mutableListOf<Span>()
        inline(text, Span(""), out, 0)
        // join neighbours with the same style
        val joined = mutableListOf<Span>()
        for (s in out) {
            val last = joined.lastOrNull()
            if (last != null && last.copy(text = "") == s.copy(text = "")) joined[joined.size - 1] = last.copy(text = last.text + s.text) else if (s.text.isNotEmpty()) joined += s
        }
        return joined
    }

    private fun inline(t: String, style: Span, out: MutableList<Span>, depth: Int) {
        val plain = StringBuilder()
        fun flush() {
            if (plain.isNotEmpty()) out += style.copy(text = plain.toString())
            plain.clear()
        }
        var i = 0
        while (i < t.length) {
            val c = t[i]
            if (c == '\\' && i + 1 < t.length && t[i + 1] in "\\`*_{}#+-.!|~>") {
                plain.append(t[i + 1])
                i += 2
                continue
            }
            if (c == '`') {
                var n = 1
                while (i + n < t.length && t[i + n] == '`') n++
                val mark = "`".repeat(n)
                val end = t.indexOf(mark, i + n)
                if (end > 0) {
                    flush()
                    out += style.copy(text = t.substring(i + n, end).let { if (n > 1) it.trim() else it }, code = true)
                    i = end + n
                } else {
                    plain.append(mark)
                    i += n
                }
                continue
            }
            if (depth < 6 && (c == '*' || c == '_' || c == '~')) {
                var n = 1
                while (i + n < t.length && t[i + n] == c && n < 3) n++
                val mark = c.toString().repeat(n)
                val useful = c != '~' || n == 2
                // "_" inside a word (snake_case) and marks followed by a blank are ordinary text
                val opens = useful && i + n < t.length && !t[i + n].isWhitespace() && (c != '_' || i == 0 || !t[i - 1].isLetterOrDigit())
                val end = if (opens) closing(t, i + n, mark) else -1
                if (end > 0) {
                    flush()
                    val inner = when {
                        c == '~' -> style.copy(strike = true)
                        n == 1 -> style.copy(italic = true)
                        n == 2 -> style.copy(bold = true)
                        else -> style.copy(bold = true, italic = true)
                    }
                    inline(t.substring(i + n, end), inner, out, depth + 1)
                    i = end + n
                } else {
                    plain.append(mark)
                    i += n
                }
                continue
            }
            if (c == '[' && style.link == null) {
                val mid = t.indexOf("](", i)
                val end = if (mid > 0) t.indexOf(')', mid) else -1
                if (mid > 0 && end > 0 && t.indexOf('\n', i).let { it < 0 || it > end }) {
                    val address = t.substring(mid + 2, end).trim().substringBefore(' ')
                    if (address.startsWith("https://") || address.startsWith("http://")) {
                        flush()
                        inline(t.substring(i + 1, mid), style.copy(link = address), out, depth + 1)
                        i = end + 1
                        continue
                    }
                }
            }
            if (c == 'h' && style.link == null && (t.startsWith("https://", i) || t.startsWith("http://", i)) && (i == 0 || !t[i - 1].isLetterOrDigit())) {
                var end = i
                while (end < t.length && !t[end].isWhitespace() && t[end] !in "<>\"`") end++
                while (end > i && t[end - 1] in ".,;:!?)]*_'") end--
                flush()
                val address = t.substring(i, end)
                out += style.copy(text = address, link = address)
                i = end
                continue
            }
            plain.append(c)
            i++
        }
        flush()
    }

    /** Where the [mark] that opened before [from] is closed, or -1. */
    private fun closing(t: String, from: Int, mark: String): Int {
        var k = t.indexOf(mark, from)
        while (k >= 0) {
            var n = mark.length
            while (k + n < t.length && t[k + n] == mark[0]) n++
            val at = if (n == 3) k + n - mark.length else k            // "***" ends an inner style first and then this one
            val after = t.getOrNull(k + n)
            val fits = n == mark.length || n == 3
            if (fits && at > from && !t[k - 1].isWhitespace() && t[k - 1] != '\\' && (mark[0] != '_' || after == null || !after.isLetterOrDigit())) return at
            k = t.indexOf(mark, k + n)
        }
        return -1
    }
}
