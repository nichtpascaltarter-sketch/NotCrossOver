package local.strata.tablet

import java.util.Random
import local.strata.tablet.ui.Block
import local.strata.tablet.ui.MarkdownParser
import local.strata.tablet.ui.Span
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class MarkdownParserTest {
    private fun blocks(s: String) = MarkdownParser.blocks(s)
    private fun spans(s: String) = MarkdownParser.spans(s)

    @Test fun blocksOfATypicalAnswer() {
        val text = """
            # Title
            First line
            second line

            1. one
               still one
            2. two
               - deeper
            * star

            > quoted
            > more

            ```python
            def f(x):
                return x ** 2
            ```
            ---
            | a | b |
            |---|:-:|
            | 1 | `x|y` |
            | 2 |
            The end
        """.trimIndent()
        assertEquals(
            listOf(
                Block.Heading(1, "Title"), Block.Paragraph("First line\nsecond line"),
                Block.Item(0, "1.", "one\nstill one"), Block.Item(0, "2.", "two"), Block.Item(1, "•", "deeper"), Block.Item(0, "•", "star"),
                Block.Quote("quoted\nmore"), Block.Code("python", "def f(x):\n    return x ** 2"), Block.Rule,
                Block.Table(listOf(listOf("a", "b"), listOf("1", "`x|y`"), listOf("2", ""))),
                Block.Paragraph("The end"),
            ),
            blocks(text),
        )
    }

    @Test fun codeThatIsStillBeingWritten() {
        assertEquals(listOf(Block.Paragraph("Look:"), Block.Code("kotlin", "val x = 1")), blocks("Look:\n```kotlin\nval x = 1"))
        assertEquals(listOf(Block.Code("", "")), blocks("```"))
        assertEquals(listOf(Block.Code("", "a\n```\nb")), blocks("````\na\n```\nb\n````"))
    }

    @Test fun codeInsideAList() = assertEquals(listOf(Block.Item(0, "1.", "Do this:"), Block.Code("sh", "ls\n  -l")), blocks("1. Do this:\n   ```sh\n   ls\n     -l\n   ```"))

    @Test fun styles() {
        assertEquals(listOf(Span("a "), Span("b", bold = true), Span(" c "), Span("d", italic = true), Span(" "), Span("e", code = true)), spans("a **b** c *d* `e`"))
        assertEquals(listOf(Span("both", bold = true, italic = true)), spans("***both***"))
        assertEquals(listOf(Span("x ", bold = true), Span("y", bold = true, italic = true)), spans("**x *y***"))
        assertEquals(listOf(Span("a ", italic = true), Span("b", bold = true, italic = true), Span(" c", italic = true)), spans("*a **b** c*"))
        assertEquals(listOf(Span("a ", italic = true), Span("b", bold = true, italic = true)), spans("*a **b***"))
        assertEquals(listOf(Span("gone", strike = true), Span(" ~5 °C")), spans("~~gone~~ ~5 °C"))
        assertEquals(listOf(Span("2 * 3 * 4 = 24 and snake_case_name")), spans("2 * 3 * 4 = 24 and snake_case_name"))
        assertEquals(listOf(Span("**not finished")), spans("**not finished"))
        assertEquals(listOf(Span("*literal*")), spans("\\*literal\\*"))
        assertEquals(listOf(Span("a * b", code = true)), spans("``a * b``"))
    }

    @Test fun links() {
        assertEquals(listOf(Span("See "), Span("the page", link = "https://example.org/a"), Span(".")), spans("See [the page](https://example.org/a)."))
        assertEquals(listOf(Span("https://example.org/x_y", link = "https://example.org/x_y"), Span(".")), spans("https://example.org/x_y."))
        // nothing but web addresses becomes a link
        assertEquals(listOf(Span("[x](javascript:alert(1))")), spans("[x](javascript:alert(1))"))
        assertEquals(listOf(Span("[x](intent://y)")), spans("[x](intent://y)"))
    }

    @Test fun nothingIsLostOrBreaks() {
        val parts = listOf("**", "*", "_", "`", "```", "~~", "[", "](", ")", "https://a.b", "\n", "\n\n", "| ", "|---|", "# ", "- ", "1. ", "> ", "word", " ", "ä", "😀", "\\", "```kotlin\n", "    ")
        val r = Random(5)
        repeat(60_000) {
            val s = buildString { repeat(1 + r.nextInt(14)) { append(parts[r.nextInt(parts.size)]) } }
            val all = blocks(s).joinToString("\n") { b ->
                when (b) {
                    is Block.Heading -> b.text
                    is Block.Paragraph -> b.text
                    is Block.Item -> b.text
                    is Block.Quote -> b.text
                    is Block.Code -> b.language + " " + b.text
                    is Block.Table -> b.rows.joinToString("\n") { it.joinToString(" ") }
                    Block.Rule -> ""
                }.let { t -> if (b is Block.Code) t else spans(t).joinToString("") { it.text } }
            }
            assertTrue("$s -> $all", s.split("word").size == all.split("word").size)
            assertTrue("$s -> $all", s.split("😀").size == all.split("😀").size)
        }
    }
}
