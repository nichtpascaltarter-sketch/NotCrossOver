package local.strata.tablet.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.Layout
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.LinkAnnotation
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextLinkStyles
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.withLink
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.Constraints
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.em

@Composable
fun Markdown(text: String, modifier: Modifier = Modifier, onCopy: (String) -> Unit = {}) {
    val blocks = remember(text) { MarkdownParser.blocks(text) }
    Column(modifier, verticalArrangement = Arrangement.spacedBy(10.dp)) {
        for (b in blocks) Block(b, onCopy)
    }
}

@Composable
private fun Block(b: Block, onCopy: (String) -> Unit) {
    val body = MaterialTheme.typography.bodyLarge
    when (b) {
        is Block.Heading -> Text(
            styled(b.text),
            Modifier.padding(top = 6.dp),
            style = when (b.level) {
                1 -> MaterialTheme.typography.headlineSmall
                2 -> MaterialTheme.typography.titleLarge
                else -> MaterialTheme.typography.titleMedium
            },
        )
        is Block.Paragraph -> Text(styled(b.text), style = body)
        is Block.Item -> Row(Modifier.padding(start = (8 + 20 * b.depth).dp)) {
            Text(b.marker, Modifier.widthIn(min = 22.dp).padding(end = 6.dp), style = body)
            Text(styled(b.text), style = body)
        }
        is Block.Quote -> Row(Modifier.height(IntrinsicSize.Min)) {
            Box(Modifier.width(3.dp).fillMaxHeight().background(MaterialTheme.colorScheme.outlineVariant))
            Text(styled(b.text), Modifier.padding(start = 12.dp), style = body, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        is Block.Code -> CodeBlock(b, onCopy)
        is Block.Table -> Table(b)
        Block.Rule -> HorizontalDivider()
    }
}

@Composable
private fun CodeBlock(b: Block.Code, onCopy: (String) -> Unit) {
    val colors = MaterialTheme.colorScheme
    Column(Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).background(colors.surfaceContainerHigh)) {
        Row(Modifier.fillMaxWidth().padding(start = 14.dp, end = 4.dp), verticalAlignment = Alignment.CenterVertically) {
            Text(b.language.ifEmpty { "code" }, Modifier.weight(1f), style = MaterialTheme.typography.labelMedium, color = colors.onSurfaceVariant)
            SmallIconButton(Icons.Copy, "Copy the code") { onCopy(b.text) }
        }
        Text(
            b.text,
            Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(start = 14.dp, end = 14.dp, bottom = 14.dp),
            style = MaterialTheme.typography.bodyMedium.copy(fontFamily = FontFamily.Monospace),
            softWrap = false,
        )
    }
}

@Composable
private fun Table(b: Block.Table) {
    val colors = MaterialTheme.colorScheme
    val style = MaterialTheme.typography.bodyMedium
    Box(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState())) {
        // column by column, so that every column is as wide as its widest cell; the rows get their height from the longest text in them
        TableGrid(b.rows.first().size, Modifier.clip(RoundedCornerShape(8.dp)).border(1.dp, colors.outlineVariant, RoundedCornerShape(8.dp))) {
            b.rows.forEachIndexed { r, row ->
                for (cell in row) Box(Modifier.background(if (r == 0) colors.surfaceContainerHigh else Color.Transparent).padding(horizontal = 12.dp, vertical = 8.dp)) {
                    Text(styled(cell), style = if (r == 0) style.copy(fontWeight = FontWeight.SemiBold) else style)
                }
            }
        }
    }
}

/** A grid whose columns are as wide as their widest cell, up to [maxCell]. */
@Composable
private fun TableGrid(columns: Int, modifier: Modifier, maxCell: Int = 340, content: @Composable () -> Unit) {
    Layout(content, modifier) { cells, _ ->
        val limit = maxCell.dp.roundToPx()
        val widths = IntArray(columns)
        cells.forEachIndexed { i, c -> widths[i % columns] = maxOf(widths[i % columns], minOf(limit, c.maxIntrinsicWidth(Int.MAX_VALUE))) }
        val rows = (cells.size + columns - 1) / columns
        val heights = IntArray(rows)
        cells.forEachIndexed { i, c -> heights[i / columns] = maxOf(heights[i / columns], c.minIntrinsicHeight(widths[i % columns])) }
        val placed = cells.mapIndexed { i, c -> c.measure(Constraints.fixed(widths[i % columns], heights[i / columns])) }
        layout(widths.sum(), heights.sum()) {
            var y = 0
            for (r in 0 until rows) {
                var x = 0
                for (k in 0 until columns) {
                    placed.getOrNull(r * columns + k)?.place(x, y)
                    x += widths[k]
                }
                y += heights[r]
            }
        }
    }
}

@Composable
fun styled(text: String): AnnotatedString {
    val link = MaterialTheme.colorScheme.primary
    val code = MaterialTheme.colorScheme.surfaceContainerHigh
    return remember(text, link, code) {
        buildAnnotatedString {
            for (s in MarkdownParser.spans(text)) {
                val style = SpanStyle(
                    fontWeight = if (s.bold) FontWeight.SemiBold else null,
                    fontStyle = if (s.italic) FontStyle.Italic else null,
                    fontFamily = if (s.code) FontFamily.Monospace else null,
                    fontSize = if (s.code) 0.94.em else TextUnit.Unspecified,
                    background = if (s.code) code else Color.Unspecified,
                    textDecoration = if (s.strike) TextDecoration.LineThrough else null,
                )
                if (s.link != null) withLink(LinkAnnotation.Url(s.link, TextLinkStyles(SpanStyle(color = link, textDecoration = TextDecoration.Underline)))) { withStyle(style) { append(s.text) } }
                else withStyle(style) { append(s.text) }
            }
        }
    }
}
