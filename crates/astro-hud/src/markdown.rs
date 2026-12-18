//! Pure-Rust Markdown renderer for the `astro-hud` CASTOR Astronomer Chat drawer.
//!
//! Zero extra crate dependencies: parses streaming-safe Markdown blocks (headings,
//! fenced code blocks, nested bullet/numbered lists, pipe tables, horizontal rules,
//! paragraphs) and inline spans (`**bold**`, `*italic*`, `` `code` ``, `[label](url)`)
//! into crisp `egui::text::LayoutJob` rich text using real bold & monospace fonts.

use eframe::egui::{
    self, text::LayoutJob, Color32, CornerRadius, FontFamily, FontId, Frame, Margin, RichText,
    Stroke, TextFormat,
};

/// Named `egui` font family registered with a true Bold typeface (`Ubuntu-B` / `Lato-Bold`).
pub const BOLD_FONT_FAMILY: &str = "hud_bold";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InlineSpan {
    Plain(String),
    Bold(String),
    Italic(String),
    Code(String),
    Link { label: String, url: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MdBlock {
    Heading {
        level: u8,
        text: String,
    },
    Bullet {
        indent: usize,
        marker: String,
        text: String,
    },
    CodeBlock {
        lang: String,
        code: String,
    },
    Table {
        headers: Vec<String>,
        rows: Vec<Vec<String>>,
    },
    HorizontalRule,
    Paragraph(String),
}

/// Render Markdown text into an `egui::Ui` with telemetry-friendly dark styling.
pub fn render_markdown(ui: &mut egui::Ui, text: &str, base_size: f32) {
    let blocks = parse_markdown_blocks(text);
    for (idx, block) in blocks.iter().enumerate() {
        if idx > 0 {
            ui.add_space(4.0);
        }
        match block {
            MdBlock::Heading { level, text } => {
                let sz = match level {
                    1 => base_size + 3.0,
                    2 => base_size + 2.0,
                    _ => base_size + 1.0,
                };
                let col = match level {
                    1 => Color32::from_rgb(105, 238, 205),
                    2 => Color32::from_rgb(125, 222, 255),
                    _ => Color32::from_rgb(175, 226, 250),
                };
                if idx > 0 {
                    ui.add_space(3.0);
                }
                let job = build_inline_layout_job(text, sz, col, true);
                ui.add(egui::Label::new(job).wrap());
            }
            MdBlock::Bullet {
                indent,
                marker,
                text,
            } => {
                let left_pad = (*indent as f32).min(3.0) * 14.0;
                ui.horizontal_top(|ui| {
                    if left_pad > 0.0 {
                        ui.add_space(left_pad);
                    }
                    ui.label(
                        RichText::new(marker)
                            .strong()
                            .size(base_size)
                            .color(Color32::from_rgb(80, 235, 190)),
                    );
                    let job = build_inline_layout_job(
                        text,
                        base_size,
                        Color32::from_rgb(225, 238, 248),
                        false,
                    );
                    ui.add(egui::Label::new(job).wrap());
                });
            }
            MdBlock::CodeBlock { lang, code } => {
                Frame::NONE
                    .fill(Color32::from_rgb(9, 15, 26))
                    .corner_radius(CornerRadius::same(6))
                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(38, 68, 98)))
                    .inner_margin(Margin::symmetric(10, 7))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        if !lang.is_empty() {
                            ui.label(
                                RichText::new(lang.to_uppercase())
                                    .monospace()
                                    .size((base_size - 3.5).max(10.0))
                                    .color(Color32::from_rgb(110, 170, 200)),
                            );
                            ui.add_space(2.0);
                        }
                        ui.add(
                            egui::Label::new(
                                RichText::new(code)
                                    .monospace()
                                    .size((base_size - 1.5).max(11.5))
                                    .color(Color32::from_rgb(165, 238, 212)),
                            )
                            .wrap(),
                        );
                    });
            }
            MdBlock::Table { headers, rows } => {
                let avail_w = ui.available_width();
                let col_count = headers.len().max(1);
                // In narrow sidebars (< 520px or < 145px per column), render each row as a crisp
                // stacked telemetry card so words never get chopped mid-syllable.
                if avail_w < 520.0 || (avail_w / col_count as f32) < 145.0 {
                    render_adaptive_table_cards(ui, headers, rows, base_size);
                } else {
                    render_wide_table_grid(ui, idx, headers, rows, base_size);
                }
            }
            MdBlock::HorizontalRule => {
                ui.add_space(2.0);
                ui.separator();
                ui.add_space(2.0);
            }
            MdBlock::Paragraph(p) => {
                let job =
                    build_inline_layout_job(p, base_size, Color32::from_rgb(225, 238, 248), false);
                ui.add(egui::Label::new(job).wrap());
            }
        }
    }
}

/// Narrow-sidebar adaptive card layout for Markdown tables (zero syllable-chopping!).
fn render_adaptive_table_cards(
    ui: &mut egui::Ui,
    headers: &[String],
    rows: &[Vec<String>],
    base_size: f32,
) {
    let text_sz = (base_size - 0.5).max(12.5);
    let key_sz = (base_size - 2.0).max(11.5);
    for (r_idx, row) in rows.iter().enumerate() {
        if r_idx > 0 {
            ui.add_space(5.0);
        }
        let fill = if r_idx % 2 == 0 {
            Color32::from_rgb(13, 22, 38)
        } else {
            Color32::from_rgb(16, 27, 45)
        };
        Frame::NONE
            .fill(fill)
            .corner_radius(CornerRadius::same(6))
            .stroke(Stroke::new(1.0_f32, Color32::from_rgb(42, 74, 106)))
            .inner_margin(Margin::symmetric(10, 7))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                // First column becomes the bold card title; if a short last column looks like
                // a status badge (3+ cols), display it cleanly alongside the title.
                if let Some(first_val) = row.first() {
                    let show_status_badge = row.len() >= 3
                        && row
                            .last()
                            .map(|s| s.len() <= 24 && !s.contains('`'))
                            .unwrap_or(false);
                    ui.horizontal_wrapped(|ui| {
                        let title_job = build_inline_layout_job(
                            first_val,
                            base_size,
                            Color32::from_rgb(120, 232, 250),
                            true,
                        );
                        ui.add(egui::Label::new(title_job).wrap());
                        if show_status_badge {
                            if let Some(last_val) = row.last() {
                                ui.add_space(6.0);
                                let badge_job = build_inline_layout_job(
                                    &format!("[{last_val}]"),
                                    key_sz,
                                    Color32::from_rgb(95, 238, 192),
                                    true,
                                );
                                ui.add(egui::Label::new(badge_job).wrap());
                            }
                        }
                    });

                    let end_idx = if show_status_badge {
                        row.len() - 1
                    } else {
                        row.len()
                    };
                    for (c_idx, cell) in row.iter().enumerate().take(end_idx).skip(1) {
                        if cell.trim().is_empty() {
                            continue;
                        }
                        ui.add_space(2.0);
                        let hdr = headers.get(c_idx).map(String::as_str).unwrap_or("");
                        if !hdr.is_empty() {
                            ui.label(
                                RichText::new(format!("{hdr}:"))
                                    .size(key_sz)
                                    .color(Color32::from_rgb(142, 178, 206)),
                            );
                        }
                        let val_job = build_inline_layout_job(
                            cell,
                            text_sz,
                            Color32::from_rgb(225, 238, 248),
                            false,
                        );
                        ui.add(egui::Label::new(val_job).wrap());
                    }
                }
            });
    }
}

/// Wide-panel horizontal-scrollable multi-column table grid (never crushes columns).
fn render_wide_table_grid(
    ui: &mut egui::Ui,
    idx: usize,
    headers: &[String],
    rows: &[Vec<String>],
    base_size: f32,
) {
    let cell_sz = (base_size - 0.5).max(12.5);
    Frame::NONE
        .fill(Color32::from_rgb(11, 18, 32))
        .corner_radius(CornerRadius::same(6))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(42, 74, 106)))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            egui::ScrollArea::horizontal()
                .id_salt(("md_tbl_scroll", idx))
                .show(ui, |ui| {
                    egui::Grid::new(ui.id().with(("md_tbl", idx)))
                        .striped(true)
                        .min_col_width(96.0)
                        .spacing(egui::Vec2::new(16.0, 6.0))
                        .show(ui, |ui| {
                            for h in headers {
                                let job = build_inline_layout_job(
                                    h,
                                    cell_sz,
                                    Color32::from_rgb(125, 225, 250),
                                    true,
                                );
                                ui.add(egui::Label::new(job));
                            }
                            ui.end_row();
                            for row in rows {
                                for cell in row {
                                    let job = build_inline_layout_job(
                                        cell,
                                        cell_sz,
                                        Color32::from_rgb(222, 236, 248),
                                        false,
                                    );
                                    ui.add(egui::Label::new(job).wrap());
                                }
                                ui.end_row();
                            }
                        });
                });
        });
}

/// Build an `egui::text::LayoutJob` for a single inline-formatted Markdown string.
fn build_inline_layout_job(
    text: &str,
    size: f32,
    base_color: Color32,
    force_bold: bool,
) -> LayoutJob {
    let mut job = LayoutJob::default();
    let bold_family = FontFamily::Name(BOLD_FONT_FAMILY.into());

    for span in parse_inline_spans(text) {
        match span {
            InlineSpan::Plain(s) => {
                job.append(
                    &s,
                    0.0,
                    TextFormat {
                        font_id: FontId::new(
                            size,
                            if force_bold {
                                bold_family.clone()
                            } else {
                                FontFamily::Proportional
                            },
                        ),
                        color: base_color,
                        ..Default::default()
                    },
                );
            }
            InlineSpan::Bold(s) => {
                job.append(
                    &s,
                    0.0,
                    TextFormat {
                        font_id: FontId::new(size, bold_family.clone()),
                        color: Color32::from_rgb(245, 252, 255),
                        ..Default::default()
                    },
                );
            }
            InlineSpan::Italic(s) => {
                job.append(
                    &s,
                    0.0,
                    TextFormat {
                        font_id: FontId::new(size, FontFamily::Proportional),
                        color: Color32::from_rgb(178, 224, 248),
                        italics: true,
                        ..Default::default()
                    },
                );
            }
            InlineSpan::Code(s) => {
                job.append(
                    &format!(" {s} "),
                    0.0,
                    TextFormat {
                        font_id: FontId::new((size - 1.0).max(11.5), FontFamily::Monospace),
                        color: Color32::from_rgb(120, 242, 202),
                        background: Color32::from_rgb(13, 24, 42),
                        ..Default::default()
                    },
                );
            }
            InlineSpan::Link { label, .. } => {
                job.append(
                    &label,
                    0.0,
                    TextFormat {
                        font_id: FontId::new(size, FontFamily::Proportional),
                        color: Color32::from_rgb(105, 208, 255),
                        underline: Stroke::new(1.0_f32, Color32::from_rgb(105, 208, 255)),
                        ..Default::default()
                    },
                );
            }
        }
    }
    job
}

/// Parse Markdown into block elements (streaming-safe for partial replies).
pub fn parse_markdown_blocks(input: &str) -> Vec<MdBlock> {
    let lines: Vec<&str> = input.lines().collect();
    let mut blocks = Vec::new();
    let mut i = 0;

    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();

        if trimmed.is_empty() {
            i += 1;
            continue;
        }

        // Fenced code block (```lang ... ```)
        if let Some(rest) = trimmed.strip_prefix("```") {
            let lang = rest.trim().to_string();
            i += 1;
            let mut code_lines = Vec::new();
            while i < lines.len() {
                if lines[i].trim().starts_with("```") {
                    i += 1;
                    break;
                }
                code_lines.push(lines[i]);
                i += 1;
            }
            blocks.push(MdBlock::CodeBlock {
                lang,
                code: code_lines.join("\n"),
            });
            continue;
        }

        // Horizontal rule
        if is_hr(trimmed) {
            blocks.push(MdBlock::HorizontalRule);
            i += 1;
            continue;
        }

        // ATX Heading (#, ##, ###)
        if let Some((level, heading_text)) = parse_heading(trimmed) {
            blocks.push(MdBlock::Heading {
                level,
                text: heading_text.to_string(),
            });
            i += 1;
            continue;
        }

        // Markdown pipe table (header row + |---|---| separator)
        if trimmed.contains('|') && i + 1 < lines.len() && is_table_separator(lines[i + 1].trim()) {
            let headers = split_table_row(trimmed);
            i += 2;
            let mut rows = Vec::new();
            while i < lines.len() {
                let row_trim = lines[i].trim();
                if row_trim.is_empty() || !row_trim.contains('|') {
                    break;
                }
                rows.push(split_table_row(row_trim));
                i += 1;
            }
            blocks.push(MdBlock::Table { headers, rows });
            continue;
        }

        // Bullet or numbered list item
        if let Some((indent, marker, text)) = parse_list_item(line) {
            blocks.push(MdBlock::Bullet {
                indent,
                marker,
                text,
            });
            i += 1;
            continue;
        }

        // Paragraph: join consecutive plain lines
        let mut para = vec![trimmed];
        i += 1;
        while i < lines.len() {
            let nxt = lines[i];
            let nt = nxt.trim();
            if nt.is_empty()
                || nt.starts_with("```")
                || is_hr(nt)
                || parse_heading(nt).is_some()
                || parse_list_item(nxt).is_some()
                || (nt.contains('|')
                    && i + 1 < lines.len()
                    && is_table_separator(lines[i + 1].trim()))
            {
                break;
            }
            para.push(nt);
            i += 1;
        }
        blocks.push(MdBlock::Paragraph(para.join(" ")));
    }

    blocks
}

/// Parse inline Markdown spans (`**bold**`, `*italic*`, `` `code` ``, `[label](url)`).
pub fn parse_inline_spans(input: &str) -> Vec<InlineSpan> {
    let mut out = Vec::new();
    let mut buf = String::new();
    let bytes = input.as_bytes();
    let mut i = 0;

    let flush_plain = |buf: &mut String, out: &mut Vec<InlineSpan>| {
        if !buf.is_empty() {
            out.push(InlineSpan::Plain(std::mem::take(buf)));
        }
    };

    while i < input.len() {
        // Inline code: `...`
        if bytes[i] == b'`' {
            if let Some(rel_end) = input[i + 1..].find('`') {
                let content = &input[i + 1..i + 1 + rel_end];
                if !content.is_empty() {
                    flush_plain(&mut buf, &mut out);
                    out.push(InlineSpan::Code(content.to_string()));
                    i += rel_end + 2;
                    continue;
                }
            }
        }

        // Bold: **...** or __...__ (supports nested inline `code` spans like **Seismo (`IU.KONO`)**)
        if (input[i..].starts_with("**") || input[i..].starts_with("__")) && i + 2 < input.len() {
            let delim = &input[i..i + 2];
            if let Some(rel_end) = input[i + 2..].find(delim) {
                let content = &input[i + 2..i + 2 + rel_end];
                if !content.is_empty() {
                    flush_plain(&mut buf, &mut out);
                    for inner in parse_inline_spans(content) {
                        match inner {
                            InlineSpan::Plain(s) => out.push(InlineSpan::Bold(s)),
                            other => out.push(other),
                        }
                    }
                    i += rel_end + 4;
                    continue;
                }
            }
        }

        // Link: [label](url)
        if bytes[i] == b'[' {
            if let Some(close_br) = input[i + 1..].find("](") {
                let label_end = i + 1 + close_br;
                let url_start = label_end + 2;
                if let Some(close_par) = input[url_start..].find(')') {
                    let label = &input[i + 1..label_end];
                    let url = &input[url_start..url_start + close_par];
                    if !label.is_empty() && !url.is_empty() {
                        flush_plain(&mut buf, &mut out);
                        out.push(InlineSpan::Link {
                            label: label.to_string(),
                            url: url.to_string(),
                        });
                        i = url_start + close_par + 1;
                        continue;
                    }
                }
            }
        }

        // Italic: *...* (single asterisk, not whitespace-padded)
        if bytes[i] == b'*' && !input[i..].starts_with("**") && i + 1 < input.len() {
            let next_ch = input[i + 1..].chars().next().unwrap_or(' ');
            if !next_ch.is_whitespace() {
                if let Some(rel_end) = input[i + 1..].find('*') {
                    let content = &input[i + 1..i + 1 + rel_end];
                    if !content.is_empty() && !content.ends_with(char::is_whitespace) {
                        flush_plain(&mut buf, &mut out);
                        out.push(InlineSpan::Italic(content.to_string()));
                        i += rel_end + 2;
                        continue;
                    }
                }
            }
        }

        // Regular UTF-8 char
        let ch = input[i..].chars().next().unwrap();
        buf.push(ch);
        i += ch.len_utf8();
    }

    flush_plain(&mut buf, &mut out);
    out
}

fn is_hr(trimmed: &str) -> bool {
    let clean: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
    clean.len() >= 3
        && (clean.chars().all(|c| c == '-')
            || clean.chars().all(|c| c == '*')
            || clean.chars().all(|c| c == '_'))
}

fn parse_heading(trimmed: &str) -> Option<(u8, &str)> {
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if (1..=4).contains(&hashes) {
        let rest = &trimmed[hashes..];
        if rest.starts_with(' ') {
            return Some((hashes as u8, rest.trim()));
        }
    }
    None
}

fn parse_list_item(line: &str) -> Option<(usize, String, String)> {
    let leading_spaces = line.bytes().take_while(|&b| b == b' ').count();
    let indent = leading_spaces / 2;
    let rest = line[leading_spaces..].trim_end();

    for prefix in ["* ", "- ", "+ "] {
        if let Some(body) = rest.strip_prefix(prefix) {
            let marker = if indent == 0 { "-" } else { ">" };
            return Some((indent, marker.to_string(), body.trim().to_string()));
        }
    }

    // Numbered list: "1. text"
    let digits = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits > 0 && digits <= 3 {
        let after = &rest[digits..];
        if let Some(body) = after.strip_prefix(". ") {
            return Some((
                indent,
                format!("{}.", &rest[..digits]),
                body.trim().to_string(),
            ));
        }
    }
    None
}

fn is_table_separator(trimmed: &str) -> bool {
    if !trimmed.contains('-') || !trimmed.contains('|') {
        return false;
    }
    trimmed
        .chars()
        .all(|c| matches!(c, '|' | '-' | ':' | ' ' | '\t'))
}

fn split_table_row(trimmed: &str) -> Vec<String> {
    let inner = trimmed.trim().trim_matches('|');
    inner.split('|').map(|c| c.trim().to_string()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_inline_bold_code_italic_and_links() {
        let spans = parse_inline_spans(
            "Check **Seismo (`IU.KONO`)** at *V=15.5* (`neo_score=100`) — see [JPL](https://ssd.jpl.nasa.gov).",
        );
        assert_eq!(
            spans,
            vec![
                InlineSpan::Plain("Check ".into()),
                InlineSpan::Bold("Seismo (".into()),
                InlineSpan::Code("IU.KONO".into()),
                InlineSpan::Bold(")".into()),
                InlineSpan::Plain(" at ".into()),
                InlineSpan::Italic("V=15.5".into()),
                InlineSpan::Plain(" (".into()),
                InlineSpan::Code("neo_score=100".into()),
                InlineSpan::Plain(") — see ".into()),
                InlineSpan::Link {
                    label: "JPL".into(),
                    url: "https://ssd.jpl.nasa.gov".into(),
                },
                InlineSpan::Plain(".".into()),
            ]
        );
    }

    #[test]
    fn parses_headings_nested_lists_tables_and_code_blocks() {
        let md = "\
## Live Sky Briefing

* **DSN:** New Horizons active
  * Canberra `DSS43` at -160 dBm

| Target | V mag | Score |
| --- | --- | --- |
| A11LaYG | 15.5 | 100 |

```json
{\"status\": \"ok\"}
```";
        let blocks = parse_markdown_blocks(md);
        assert_eq!(blocks.len(), 5);
        assert_eq!(
            blocks[0],
            MdBlock::Heading {
                level: 2,
                text: "Live Sky Briefing".into()
            }
        );
        assert_eq!(
            blocks[1],
            MdBlock::Bullet {
                indent: 0,
                marker: "-".into(),
                text: "**DSN:** New Horizons active".into()
            }
        );
        assert_eq!(
            blocks[2],
            MdBlock::Bullet {
                indent: 1,
                marker: ">".into(),
                text: "Canberra `DSS43` at -160 dBm".into()
            }
        );
        assert_eq!(
            blocks[3],
            MdBlock::Table {
                headers: vec!["Target".into(), "V mag".into(), "Score".into()],
                rows: vec![vec!["A11LaYG".into(), "15.5".into(), "100".into()]],
            }
        );
        assert_eq!(
            blocks[4],
            MdBlock::CodeBlock {
                lang: "json".into(),
                code: "{\"status\": \"ok\"}".into(),
            }
        );
    }
}
