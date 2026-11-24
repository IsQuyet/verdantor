use std::{ffi::OsStr, path::Path, path::PathBuf};

use proc_macro2::Span;
use syn::{
    Attribute, Item, Meta, Token,
    parse::Parser,
    punctuated::Punctuated,
    spanned::Spanned,
    visit::{self, Visit},
};

use super::config::Category;

#[derive(Debug, Default, Eq, PartialEq)]
pub(super) struct LineCounts {
    pub(super) production: usize,
    pub(super) test: usize,
}

impl LineCounts {
    pub(super) fn get(&self, category: Category) -> usize {
        match category {
            Category::Production => self.production,
            Category::Test => self.test,
        }
    }
}

#[derive(Default)]
struct TestSpanCollector {
    spans: Vec<(usize, usize)>,
}

pub(super) fn count_lines(
    path: &Path,
    source: &str,
    test_target_roots: &[PathBuf],
) -> Result<LineCounts, String> {
    let total = source.lines().count();
    if is_test_target_file(path, test_target_roots) {
        return Ok(LineCounts {
            production: 0,
            test: total,
        });
    }

    let syntax = syn::parse_file(source)
        .map_err(|error| format!("解析 Rust 文件 {} 失败：{error}", path.display()))?;
    let mut collector = TestSpanCollector::default();
    collector.visit_file(&syntax);

    let mut test_lines = vec![false; total];
    for (start, end) in collector.spans {
        if start == 0 || end < start {
            continue;
        }
        for line in start..=end.min(total) {
            test_lines[line - 1] = true;
        }
    }
    let test = test_lines.iter().filter(|is_test| **is_test).count();
    Ok(LineCounts {
        production: total - test,
        test,
    })
}

fn is_test_target_file(path: &Path, test_target_roots: &[PathBuf]) -> bool {
    if path
        .components()
        .any(|component| component.as_os_str() == OsStr::new("tests"))
        || path
            .file_name()
            .is_some_and(|name| name == OsStr::new("tests.rs"))
    {
        return true;
    }
    test_target_roots.iter().any(|root| {
        if path == root {
            return true;
        }
        let Some(parent) = root.parent() else {
            return false;
        };
        let Some(stem) = root.file_stem() else {
            return false;
        };
        let module_directory = if stem == OsStr::new("mod") {
            parent.to_path_buf()
        } else {
            parent.join(stem)
        };
        path.starts_with(module_directory)
    })
}

impl TestSpanCollector {
    fn record(&mut self, span: Span, attributes: &[Attribute]) {
        let mut start = span.start().line;
        let end = span.end().line;
        for attribute in attributes
            .iter()
            .filter(|attribute| is_test_only_attribute(attribute))
        {
            start = start.min(attribute.span().start().line);
        }
        self.spans.push((start, end));
    }
}

fn is_test_only_attribute(attribute: &Attribute) -> bool {
    if attribute.path().is_ident("test") || attribute.path().is_ident("bench") {
        return true;
    }
    let path = attribute
        .path()
        .segments
        .iter()
        .map(|segment| segment.ident.to_string())
        .collect::<Vec<_>>();
    if matches!(path.as_slice(), [crate_name, test] if (crate_name == "tokio" || crate_name == "async_std") && test == "test")
    {
        return true;
    }
    attribute.path().is_ident("cfg")
        && matches!(&attribute.meta, Meta::List(list) if cfg_meta_is_test_only(list))
}

fn cfg_meta_is_test_only(list: &syn::MetaList) -> bool {
    let Ok(metas) = Punctuated::<Meta, Token![,]>::parse_terminated.parse2(list.tokens.clone())
    else {
        return false;
    };
    metas.len() == 1 && meta_is_test_only(&metas[0])
}

fn meta_is_test_only(meta: &Meta) -> bool {
    match meta {
        Meta::Path(path) => path.is_ident("test"),
        Meta::List(list) if list.path.is_ident("all") => {
            let Ok(metas) =
                Punctuated::<Meta, Token![,]>::parse_terminated.parse2(list.tokens.clone())
            else {
                return false;
            };
            metas.iter().any(meta_is_test_only)
        }
        Meta::List(list) if list.path.is_ident("any") => {
            let Ok(metas) =
                Punctuated::<Meta, Token![,]>::parse_terminated.parse2(list.tokens.clone())
            else {
                return false;
            };
            !metas.is_empty() && metas.iter().all(meta_is_test_only)
        }
        Meta::List(_) | Meta::NameValue(_) => false,
    }
}

fn item_attributes(item: &Item) -> &[Attribute] {
    match item {
        Item::Const(item) => &item.attrs,
        Item::Enum(item) => &item.attrs,
        Item::ExternCrate(item) => &item.attrs,
        Item::Fn(item) => &item.attrs,
        Item::ForeignMod(item) => &item.attrs,
        Item::Impl(item) => &item.attrs,
        Item::Macro(item) => &item.attrs,
        Item::Mod(item) => &item.attrs,
        Item::Static(item) => &item.attrs,
        Item::Struct(item) => &item.attrs,
        Item::Trait(item) => &item.attrs,
        Item::TraitAlias(item) => &item.attrs,
        Item::Type(item) => &item.attrs,
        Item::Union(item) => &item.attrs,
        Item::Use(item) => &item.attrs,
        _ => &[],
    }
}

fn impl_item_attributes(item: &syn::ImplItem) -> &[Attribute] {
    match item {
        syn::ImplItem::Const(item) => &item.attrs,
        syn::ImplItem::Fn(item) => &item.attrs,
        syn::ImplItem::Macro(item) => &item.attrs,
        syn::ImplItem::Type(item) => &item.attrs,
        _ => &[],
    }
}

fn trait_item_attributes(item: &syn::TraitItem) -> &[Attribute] {
    match item {
        syn::TraitItem::Const(item) => &item.attrs,
        syn::TraitItem::Fn(item) => &item.attrs,
        syn::TraitItem::Macro(item) => &item.attrs,
        syn::TraitItem::Type(item) => &item.attrs,
        _ => &[],
    }
}

fn foreign_item_attributes(item: &syn::ForeignItem) -> &[Attribute] {
    match item {
        syn::ForeignItem::Fn(item) => &item.attrs,
        syn::ForeignItem::Static(item) => &item.attrs,
        syn::ForeignItem::Type(item) => &item.attrs,
        syn::ForeignItem::Macro(item) => &item.attrs,
        _ => &[],
    }
}

impl<'ast> Visit<'ast> for TestSpanCollector {
    fn visit_item(&mut self, item: &'ast Item) {
        let attributes = item_attributes(item);
        if attributes.iter().any(is_test_only_attribute) {
            self.record(item.span(), attributes);
        }
        visit::visit_item(self, item);
    }

    fn visit_impl_item(&mut self, item: &'ast syn::ImplItem) {
        let attributes = impl_item_attributes(item);
        if attributes.iter().any(is_test_only_attribute) {
            self.record(item.span(), attributes);
        }
        visit::visit_impl_item(self, item);
    }

    fn visit_trait_item(&mut self, item: &'ast syn::TraitItem) {
        let attributes = trait_item_attributes(item);
        if attributes.iter().any(is_test_only_attribute) {
            self.record(item.span(), attributes);
        }
        visit::visit_trait_item(self, item);
    }

    fn visit_foreign_item(&mut self, item: &'ast syn::ForeignItem) {
        let attributes = foreign_item_attributes(item);
        if attributes.iter().any(is_test_only_attribute) {
            self.record(item.span(), attributes);
        }
        visit::visit_foreign_item(self, item);
    }
}
