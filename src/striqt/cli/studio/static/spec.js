// the Spec tab: the section list, the toolbar, the messages, and the section
// renderers over the editor schema and the merged spec tree.
//
// A `schema`, `spec`, or `state` message re-renders the grid only while the tab is
// shown; otherwise the tab is marked dirty and renders when it is next shown.

import {
    el, isObject, addTitle, iconButton, preOf, busy, shortPath, lockIcon,
} from './util.js';
import {
    pointer, child, parentPointer, valueAt, shortName, presentKeys, scalarText, entryText,
    portCount, setEdit, insertEdit,
} from './spec_yaml.js';
import {
    fieldTip, errorsAt, markProvenance, markErrors, sectionShell, renderGrid, entryHeader,
    fieldRows,
} from './spec_grid.js';

// the groups of the section list, in order; a section named in no group is listed
// under `other`
const NAV_GROUPS = [
    ['hardware', ['source', 'peripherals', 'sensor', 'ports']],
    ['sweep', ['captures', 'loops', 'by_source', 'analysis', 'options']],
    ['output', ['sink', 'plot_hint']],
];
// the name of the list item that shows every section of kind `field` in one grid
const FIELDS_ITEM = 'fields';
// the fields of the spec that a `by_source` entry replaces
const ENTRY_FIELDS = ['captures', 'ports', 'peripherals', 'sensor'];

// The items of the section list as [{label, items: [{name, sections}]}]: the groups
// of NAV_GROUPS, then `other` with the remaining sections in schema order and one
// item for the sections of kind `field`.
function navGroups(schema) {
    const byName = new Map(schema.sections.map((s) => [s.name, s]));
    const grouped = new Set();
    const groups = [];
    for (const [label, names] of NAV_GROUPS) {
        const items = names.filter((n) => byName.has(n) && byName.get(n).kind !== 'field')
            .map((n) => ({ name: n, sections: [byName.get(n)] }));
        items.forEach((item) => grouped.add(item.name));
        groups.push({ label, items });
    }
    const rest = schema.sections.filter((s) => !grouped.has(s.name));
    const other = rest.filter((s) => s.kind !== 'field')
        .map((s) => ({ name: s.name, sections: [s] }));
    const fields = rest.filter((s) => s.kind === 'field');
    if (fields.length) {
        other.push({ name: FIELDS_ITEM, sections: fields });
    }
    groups.push({ label: 'other', items: other });
    return groups.filter((g) => g.items.length);
}

function sourceKeys(ctx) {
    const mapping = ctx.tree.by_source;
    return isObject(mapping) ? Object.keys(mapping) : [];
}

function isEmpty(value) {
    return value === undefined || value === null
        || (Array.isArray(value) && value.length === 0)
        || (isObject(value) && Object.keys(value).length === 0);
}

// whether the top-level `section` has no value in a spec with `by_source` entries,
// which set that field for each source
function setBySource(section, ctx) {
    return ENTRY_FIELDS.includes(section.name)
        && sourceKeys(ctx).length > 0
        && isEmpty(ctx.tree[section.name]);
}

// %% the tab

export function init(app) {
    const panel = document.getElementById('tab-spec');
    panel.innerHTML = '';
    const nav = el('nav', 'spec-nav');
    const editor = el('div', 'spec-editor');
    const toolbar = el('div', 'spec-toolbar');
    const legend = el('div', 'spec-legend');
    const actions = el('div', 'spec-actions');
    const messages = el('div', 'spec-messages');
    const body = el('fieldset', 'spec-body');
    toolbar.append(legend, actions);
    editor.append(toolbar, messages, body);
    panel.append(nav, editor);

    let selected = null;
    // false until a click names a section; the default section is chosen again on
    // each render until then, since the spec arrives after the schema
    let chosen = false;
    // the `by_source` key shown in the Spec tab; null selects the first key
    const view = { sourceKey: null };
    let dirty = true;
    let lastValidation = null;
    // pointers of per-port fields resized to a new port count, until edited
    const review = new Set();

    app.on('schema', scheduleRender);
    app.on('spec', scheduleRender);
    app.on('state', (msg) => {
        renderActions();
        const key = JSON.stringify([
            msg.validation, msg.editable, msg.changed_sections || [], msg.mode,
            msg.apply_error, msg.radio ? [msg.radio.source_id, msg.radio.source_name] : null,
        ]);
        if (key !== lastValidation) {
            lastValidation = key;
            scheduleRender();
        } else {
            renderMessages(context());
        }
    });
    app.on('connection', renderActions);
    app.onTab('spec', () => {
        if (dirty) {
            render();
        }
    });

    function scheduleRender() {
        if (panel.hidden) {
            dirty = true;
        } else {
            render();
        }
    }

    function sendEdits(edits, reviewed = []) {
        for (const edit of edits) {
            review.delete(edit.pointer);
            review.delete(parentPointer(edit.pointer));
        }
        for (const ptr of reviewed) {
            review.add(ptr);
        }
        app.send({ type: 'edit', edits });
    }

    function context() {
        const spec = app.latest.spec;
        const state = app.latest.state;
        const hasTree = !!(spec && spec.tree);
        return {
            tree: hasTree ? spec.tree : {},
            hasTree,
            origin: spec ? spec.origin : {},
            regions: spec ? spec.regions : {},
            files: spec ? spec.files : [],
            errors: state ? state.validation.errors : [],
            editable: !!(state && state.editable) && hasTree,
            // the sections with file values that differ from the spec applied last
            changed: new Set(state ? state.changed_sections || [] : []),
            busy: !!state && busy(state.mode),
            applyError: state ? state.apply_error || null : null,
            review,
            schema: app.latest.schema ? app.latest.schema.schema : null,
            // the id and name of the open source, when the state message has them
            radio: state && isObject(state.radio) ? state.radio : null,
            view,
            show: (name) => {
                chosen = true;
                selected = name;
                render();
            },
            render,
            send: sendEdits,
            revert: (section) => app.send({ type: 'revert', section }),
        };
    }

    function render() {
        dirty = false;
        const schema = app.latest.schema ? app.latest.schema.schema : null;
        const ctx = context();
        renderNav(schema, ctx);
        renderLegend(ctx);
        renderActions();
        renderMessages(ctx);

        const focus = focusedControl();
        const scroll = [body.scrollTop, body.scrollLeft];
        body.innerHTML = '';
        body.disabled = !ctx.editable;
        if (!schema) {
            body.append(el('p', 'placeholder', 'Waiting for the schema...'));
            return;
        }
        if (!app.latest.spec) {
            body.append(el('p', 'placeholder', 'Waiting for the spec...'));
            return;
        }
        if (!ctx.hasTree) {
            body.append(el('p', 'note warn', 'JSON specs are read-only in the page'));
        }
        const item = navGroups(schema).flatMap((g) => g.items).find((i) => i.name === selected);
        if (item && item.name === FIELDS_ITEM) {
            body.append(renderFields(item.sections, ctx));
        } else if (item) {
            body.append(renderSection(item.sections[0], ctx));
        }
        [body.scrollTop, body.scrollLeft] = scroll;
        restoreFocus(focus);
    }

    // the control under edit when a message re-renders the grid, with text the user
    // typed since the last commit
    function focusedControl() {
        const active = document.activeElement;
        if (!active || !body.contains(active) || !active.dataset.pointer) {
            return null;
        }
        const typed = active.dataset.initial !== undefined && active.value !== active.dataset.initial;
        return {
            pointer: active.dataset.pointer,
            value: typed ? active.value : null,
            start: active.selectionStart,
        };
    }

    function restoreFocus(focus) {
        if (!focus) {
            return;
        }
        const selector = `input[data-pointer="${CSS.escape(focus.pointer)}"], `
            + `select[data-pointer="${CSS.escape(focus.pointer)}"]`;
        const again = body.querySelector(selector);
        if (!again) {
            return;
        }
        if (focus.value !== null) {
            again.value = focus.value;
        }
        again.focus();
        if (typeof focus.start === 'number' && again.type === 'text') {
            again.setSelectionRange(focus.start, focus.start);
        }
    }

    function renderNav(schema, ctx) {
        nav.innerHTML = '';
        if (!schema) {
            return;
        }
        const groups = navGroups(schema);
        const items = groups.flatMap((g) => g.items);
        if (!chosen || !items.some((i) => i.name === selected)) {
            const first = (sourceKeys(ctx).length ? items.find((i) => i.name === 'by_source') : null)
                || items.find((i) => i.name === 'captures')
                || items.find((i) => !i.sections[0].read_only)
                || items[0];
            selected = first ? first.name : null;
        }
        const title = el('div', 'spec-nav-title panel-heading', shortName(schema.action_cls));
        title.title = schema.action_cls;
        nav.append(title);
        for (const group of groups) {
            nav.append(el('div', 'spec-nav-group', group.label));
            for (const item of group.items) {
                nav.append(navButton(item, ctx));
            }
        }
    }

    function navButton(item, ctx) {
        const button = el('button', 'spec-nav-item');
        button.type = 'button';
        button.append(el('span', 'spec-nav-name', item.name));
        if (item.sections.every((s) => s.read_only)) {
            button.classList.add('read-only');
            button.append(lockIcon());
        }
        if (item.sections.some((s) => setBySource(s, ctx))) {
            button.classList.add('unset');
            button.title = 'set for each source in by_source';
        }
        if (item.name === selected) {
            button.classList.add('active');
        }
        if (item.sections.some((s) => ctx.changed.has(s.name))) {
            button.classList.add('changed');
            addTitle(button, 'edited since the last apply');
        }
        if (item.sections.some((s) => errorsAt(pointer([s.name]), ctx).length)) {
            button.classList.add('invalid');
        }
        button.addEventListener('click', () => {
            chosen = true;
            selected = item.name;
            render();
        });
        return button;
    }

    // the file name with its parent directory; the tooltip has the path as written
    // in the spec message
    function renderLegend(ctx) {
        legend.innerHTML = '';
        ctx.files.forEach((name, i) => {
            const item = el('span', 'legend-item');
            const swatch = el('span', 'swatch');
            swatch.dataset.file = String(i);
            item.append(swatch, el('span', 'legend-name', shortPath(name)));
            item.title = name;
            legend.append(item);
        });
    }

    function renderActions() {
        actions.innerHTML = '';
        const state = app.latest.state;
        if (!state) {
            return;
        }
        const changed = state.changed_sections || [];
        const blocked = busy(state.mode);
        if (!state.editable) {
            actions.append(el('span', 'note warn', 'JSON specs are read-only in the page'));
        }
        if (state.applied_differs) {
            const note = el('span', 'note warn', 'not applied');
            note.title = 'the edited spec differs from the applied one';
            actions.append(note);
        }
        if (changed.length && state.editable) {
            const revert = el('button', 'revert-button button outline', 'Revert');
            revert.type = 'button';
            revert.disabled = blocked || !app.connected();
            revert.title = `discard the edits since the last apply to: ${changed.join(', ')}`;
            revert.addEventListener('click', () => {
                for (const section of changed) {
                    app.send({ type: 'revert', section });
                }
            });
            actions.append(revert);
        }
        const apply = el('button', 'apply-button button', 'Apply');
        apply.type = 'button';
        if (changed.length) {
            apply.classList.add('pending');
            apply.append(el('span', 'change-count', String(changed.length)));
        }
        apply.disabled = !(state.validation.ok && state.editable && app.connected() && !blocked);
        apply.title = blocked ? 'stop the run before applying the spec'
            : !state.validation.ok ? 'the spec files do not validate'
                : 'apply the edited spec to the acquisition';
        if (changed.length) {
            addTitle(apply, `edited since the last apply: ${changed.join(', ')}`);
        }
        apply.addEventListener('click', () => app.send({ type: 'apply' }));
        actions.append(apply);
    }

    function renderMessages(ctx) {
        messages.innerHTML = '';
        const texts = ctx.errors.map((e) => (e.path ? `${e.path}: ` : '') + e.message);
        if (ctx.applyError) {
            texts.unshift(`apply failed: ${ctx.applyError.split('\n').filter(Boolean).pop()}`);
        }
        messages.hidden = texts.length === 0;
        for (const text of texts) {
            messages.append(el('div', 'message', text));
        }
    }
}

// %% the sections

// `at` is the pointer of the section value when the section is a field of a
// `by_source` entry; null for a top-level field of the spec
function renderSection(section, ctx, at = null) {
    if (at === null && setBySource(section, ctx)) {
        return renderSetBySource(section, ctx);
    }
    switch (section.kind) {
        case 'struct_list':
            return renderStructList(section, ctx, at);
        case 'tagged_list':
            return renderTaggedList(section, ctx, at);
        case 'struct':
            return renderStruct(section, ctx, at);
        case 'optional_struct_dict':
            return renderOptionalStructDict(section, ctx);
        case 'struct_dict':
            return renderStructDict(section, ctx);
        default:
            return renderOpaque(section, ctx, at);
    }
}

function basePointer(section, at) {
    return at === null ? pointer([section.name]) : at;
}

// one line in place of an empty grid, with a button that shows `by_source`
function renderSetBySource(section, ctx) {
    const wrap = sectionShell(section, ctx);
    const line = el('p', 'note by-source-note');
    const link = el('button', 'link-button', 'by_source');
    link.type = 'button';
    link.addEventListener('click', () => ctx.show('by_source'));
    line.append(`${section.name} is set for each source in `, link);
    wrap.append(line);
    return wrap;
}

// the sections of kind `field` as the rows of one grid at the root of the spec
function renderFields(sections, ctx) {
    const wrap = el('section', 'spec-section');
    const header = el('header', 'section-header');
    header.append(el('h2', '', FIELDS_ITEM));
    const changed = sections.map((s) => s.name).filter((name) => ctx.changed.has(name));
    if (changed.length && ctx.editable) {
        const revert = el('button', 'revert-button button outline', 'Revert');
        revert.type = 'button';
        revert.title = `discard the edits since the last apply to: ${changed.join(', ')}`;
        revert.disabled = ctx.busy;
        revert.addEventListener('click', () => changed.forEach((name) => ctx.revert(name)));
        header.append(revert);
    }
    wrap.append(header);
    const fields = sections.map((s) => s.field);
    wrap.append(renderGrid(fields, [{ pointer: '' }], ctx, { single: true }));
    return wrap;
}

// the key of the entry for the open source: the source id, else the source name
function openSourceKey(keys, radio) {
    if (!radio) {
        return null;
    }
    for (const key of [radio.source_id, radio.source_name]) {
        if (key !== null && key !== undefined && keys.includes(String(key))) {
            return String(key);
        }
    }
    return null;
}

// A mapping from a key to a struct (`by_source`): one tab per key, the key of the
// open source first, and the fields of the selected entry as nested sections.
function renderStructDict(section, ctx) {
    const base = pointer([section.name]);
    const wrap = sectionShell(section, ctx);
    const mapping = valueAt(ctx.tree, base);
    const keys = isObject(mapping) ? Object.keys(mapping) : [];
    if (keys.length === 0) {
        const names = section.entries.map((s) => s.name).join(', ');
        wrap.append(el('p', 'placeholder', `no entries: every source runs the top-level ${names}`));
        return wrap;
    }
    const open = openSourceKey(keys, ctx.radio);
    const ordered = open === null ? keys : [open, ...keys.filter((k) => k !== open)];
    const current = keys.includes(ctx.view.sourceKey) ? ctx.view.sourceKey : ordered[0];
    const tabs = el('div', 'source-tabs');
    tabs.setAttribute('role', 'tablist');
    for (const key of ordered) {
        const ptr = child(base, key);
        const tab = el('button', 'source-tab');
        tab.type = 'button';
        tab.dataset.key = key;
        tab.setAttribute('role', 'tab');
        tab.setAttribute('aria-selected', String(key === current));
        tab.append(el('span', 'source-key', key));
        if (key === open) {
            tab.classList.add('open');
            tab.append(el('span', 'source-open', 'open'));
            tab.title = 'the entry for the open source';
        }
        if (key === current) {
            tab.classList.add('active');
        }
        markProvenance(tab, ptr, ctx);
        markErrors(tab, ptr, ctx);
        tab.addEventListener('click', () => {
            ctx.view.sourceKey = key;
            ctx.render();
        });
        tabs.append(tab);
    }
    wrap.append(tabs);
    if (open === null && ctx.radio && ctx.radio.source_id) {
        const names = [ctx.radio.source_id, ctx.radio.source_name].filter(Boolean).join(' / ');
        wrap.append(el('p', 'note warn', `no entry for the open source (${names})`));
    }
    const entry = child(base, current);
    for (const sub of section.entries) {
        wrap.append(renderSection(sub, ctx, child(entry, sub.name)));
    }
    return wrap;
}

function renderStructList(section, ctx, at = null) {
    const base = basePointer(section, at);
    const items = valueAt(ctx.tree, base);
    const list = Array.isArray(items) ? items : [];
    const fields = section.schema.fields;
    const wrap = sectionShell(section, ctx, at);
    const columns = list.map((item, i) => ({
        pointer: child(base, i),
        label: `#${i}`,
        span: portCount(item),
        capture: { pointer: child(base, i), item, fields },
        removable: true,
    }));
    const add = () => {
        // the copy goes into the file as one flow mapping of the keys present in
        // the tree, so no schema default is written as a key
        const last = list[list.length - 1];
        const text = isObject(last) ? entryText(last, fields) : '{}';
        ctx.send([insertEdit(base, text, ctx)]);
    };
    wrap.append(renderGrid(fields, columns, ctx, {
        heads: true, add, addTitle: 'add a copy of the last entry',
    }));
    return wrap;
}

function renderStruct(section, ctx, at = null) {
    const wrap = sectionShell(section, ctx, at);
    if (section.schema.fields.length === 0) {
        wrap.append(el('p', 'placeholder', 'no fields'));
    } else {
        const columns = [{ pointer: basePointer(section, at) }];
        wrap.append(renderGrid(section.schema.fields, columns, ctx, { single: true }));
    }
    return wrap;
}

// the rows of a loop variant: `field` before the rest in schema order; a `repeat`
// loop has no field, so that row is not shown
function loopRows(variant, tag) {
    const fields = variant.fields.filter((f) => f.name !== tag);
    if (variant.tag_value === 'repeat') {
        return fields.filter((f) => f.name !== 'field');
    }
    const first = fields.filter((f) => f.name === 'field');
    return [...first, ...fields.filter((f) => !first.includes(f))];
}

// the names a loop may step: the editable capture fields other than `port`
function loopFieldOptions(ctx) {
    const sections = ctx.schema ? ctx.schema.sections : [];
    const names = new Set();
    const captures = sections.find((s) => s.name === 'captures' && s.kind === 'struct_list');
    for (const f of captures ? captures.schema.fields : []) {
        if (f.name !== 'port' && !['opaque', 'dict', 'struct'].includes(f.kind)) {
            names.add(f.name);
        }
    }
    return [...names];
}

// the `field` control of a loop: a select over `loopFieldOptions`, with the
// current name kept as an option when it is not in the list
function loopFieldControl() {
    return (field, ptr, value, present, ctx) => {
        const options = loopFieldOptions(ctx);
        const select = el('select', 'text-input');
        select.dataset.pointer = ptr;
        if (!present) {
            select.append(el('option', '', ''));
        } else if (!options.includes(String(value))) {
            select.append(el('option', '', String(value)));
        }
        for (const name of options) {
            select.append(el('option', '', name));
        }
        select.value = present ? String(value) : '';
        select.addEventListener('change', () => {
            if (select.value !== '') {
                ctx.send([setEdit(ptr, scalarText(select.value, 'string'), ctx)]);
            }
        });
        return select;
    };
}

function renderTaggedList(section, ctx, at = null) {
    const base = basePointer(section, at);
    const items = valueAt(ctx.tree, base);
    const list = Array.isArray(items) ? items : [];
    const schema = section.schema;
    const tag = schema.tag;
    const wrap = sectionShell(section, ctx, at);
    list.forEach((item, i) => {
        const ptr = child(base, i);
        const card = el('div', 'entry');
        const head = entryHeader(ptr, `#${i}`, ctx, () => {
            ctx.send([{ pointer: ptr, op: 'delete' }]);
        });
        const current = isObject(item) ? item[tag] : undefined;
        const variant = schema.variants.find((v) => v.tag_value === current);
        // a Repeat is the outermost loop, so only loop 0 is offered `repeat`; a
        // later loop that is `repeat` keeps its value in the list to be changed
        const offered = schema.variants.filter((v) => i === 0 || v.tag_value !== 'repeat');
        const select = el('select');
        select.dataset.pointer = child(ptr, tag);
        if (!variant) {
            select.append(el('option', '', current === undefined ? '' : String(current)));
        } else if (!offered.includes(variant)) {
            const option = el('option', '', variant.tag_value);
            option.value = variant.tag_value;
            select.append(option);
        }
        for (const v of offered) {
            const option = el('option', '', v.tag_value);
            option.value = v.tag_value;
            select.append(option);
        }
        select.value = variant ? variant.tag_value : select.options[0].value;
        // a new kind keeps the keys of the entry declared by the new variant
        select.addEventListener('change', () => {
            const next = schema.variants.find((v) => v.tag_value === select.value);
            if (!next) {
                return;
            }
            const kept = { [tag]: next.tag_value, ...presentKeys(item, next.fields) };
            ctx.send([setEdit(ptr, entryText(kept, next.fields), ctx)]);
        });
        head.insertBefore(select, head.lastChild);
        card.append(head);
        if (variant) {
            card.append(renderGrid(loopRows(variant, tag), [{ pointer: ptr }], ctx, {
                controls: { field: loopFieldControl(item) },
            }));
        } else {
            card.append(preOf(item));
        }
        wrap.append(card);
    });
    const addRow = el('div', 'add-row');
    addRow.append(iconButton('+', 'add an entry', () => {
        // a loop entry starts as a `list` loop; an entry of another list starts as
        // null where None is accepted, else as the first variant
        const text = section.name === 'loops'
            ? JSON.stringify({ [tag]: 'list', field: '', values: [] })
            : schema.optional ? 'null' : JSON.stringify({ [tag]: schema.variants[0].tag_value });
        ctx.send([insertEdit(base, text, ctx)]);
    }, 'add'));
    wrap.append(addRow);
    return wrap;
}

// the width (in ch) of the longest field label over the rows of `fields`: the name,
// the units, the required mark, and 2 ch per nesting level; the class name of a
// group heading is in the same column
function fieldLabelWidth(fields) {
    let width = 0;
    for (const row of fieldRows(fields)) {
        // a heading is in a font 0.9 times as wide as the font of a field name
        width = Math.max(width, Math.ceil(0.9 * shortName(row.owner).length) - 2);
        const units = row.field.units ? row.field.units.length + 1 : 0;
        const required = row.field.required ? 2 : 0;
        width = Math.max(width, row.field.name.length + units + required + 2 * row.depth);
    }
    return width;
}

function renderOptionalStructDict(section, ctx) {
    const base = pointer([section.name]);
    const mapping = valueAt(ctx.tree, base);
    const table = isObject(mapping) ? mapping : {};
    const wrap = sectionShell(section, ctx);
    const known = new Set();
    // one field-name column width for every measurement table of the section
    let labelWidth = 0;
    for (const field of section.schema.fields) {
        known.add(field.name);
        const ptr = child(base, field.name);
        const enabled = table[field.name] !== undefined && table[field.name] !== null;
        const item = el('div', 'measurement');
        const toggle = el('label', 'measurement-toggle');
        const box = el('input');
        box.type = 'checkbox';
        box.checked = enabled;
        box.dataset.pointer = ptr;
        box.addEventListener('change', () => {
            if (box.checked) {
                ctx.send([setEdit(ptr, '{}', ctx)]);
            } else {
                ctx.send([{ pointer: ptr, op: 'delete' }]);
            }
        });
        toggle.append(box, el('span', 'measurement-name', field.name));
        addTitle(toggle, fieldTip(field));
        if (enabled) {
            markProvenance(toggle, ptr, ctx);
            markErrors(toggle, ptr, ctx);
        }
        item.append(toggle);
        if (enabled && field.fields.length) {
            labelWidth = Math.max(labelWidth, fieldLabelWidth(field.fields));
            item.append(renderGrid(field.fields, [{ pointer: ptr }], ctx, { single: true }));
        }
        wrap.append(item);
    }
    wrap.style.setProperty('--field-col', `${labelWidth + 3}ch`);
    for (const key of Object.keys(table)) {
        if (known.has(key)) {
            continue;
        }
        const ptr = child(base, key);
        const card = el('div', 'entry');
        card.append(entryHeader(ptr, key, ctx, () => {
            ctx.send([{ pointer: ptr, op: 'delete' }]);
        }));
        card.append(preOf(table[key]));
        wrap.append(card);
    }
    return wrap;
}

function renderOpaque(section, ctx, at = null) {
    const wrap = sectionShell(section, ctx, at);
    const value = valueAt(ctx.tree, basePointer(section, at));
    wrap.append(preOf(value === undefined ? section.field.default : value));
    wrap.append(el('p', 'placeholder', 'this section is edited in the file'));
    return wrap;
}
