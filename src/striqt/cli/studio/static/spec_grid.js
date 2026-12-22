// the grid of the Spec tab: the rows of a schema, the provenance and validation
// marks, the value cells and their controls, and the per-port cells of a capture.
//
// Every function takes the `ctx` built by spec.js: `tree`, `origin`, `regions`,
// `files`, `errors`, `editable`, `changed`, `busy`, `review`, `schema`, `radio`,
// `view` (`sourceKey`, the `by_source` key selected in a per-source section),
// `render`, `send`, and `revert(section)`.

import { el, isObject, addTitle, iconButton, lockIcon } from './util.js';
import {
    pointer, child, parentPointer, valueAt, shortName, scalarText, flowText, displayText,
    typedText, setEdit, commit, resizePorts,
} from './spec_yaml.js';

// %% schema fields

export function fieldTip(field) {
    return field.description || field.standard_name || '';
}

export function isReadOnly(field) {
    return field.read_only
        || field.kind === 'opaque'
        || field.kind === 'dict'
        || (field.kind === 'struct' && (field.variants.length > 0 || field.fields.length === 0));
}

// the rows of a grid: one per field, with the rows of a nested struct after its own
// row; `owner` is the owner of the top-level field for the group label
export function fieldRows(fields, path = [], depth = 0, owner = null) {
    const rows = [];
    for (const field of fields) {
        const groupOwner = depth === 0 ? field.owner : owner;
        const nested = field.kind === 'struct' && !isReadOnly(field);
        const fieldPath = [...path, field.name];
        rows.push({ field, path: fieldPath, depth, container: nested, owner: groupOwner });
        if (nested) {
            rows.push(...fieldRows(field.fields, fieldPath, depth + 1, groupOwner));
        }
    }
    return rows;
}

// %% provenance and validation marks

// the file index that holds `ptr`, or that would receive a new key at `ptr`: the
// last file of the nearest region, else the origin of the nearest ancestor
export function fileOf(ptr, ctx) {
    for (let p = ptr; ; p = parentPointer(p)) {
        const region = ctx.regions[p];
        if (region && region.length) {
            return region[region.length - 1];
        }
        const origin = ctx.origin[p];
        if (origin) {
            return origin[0];
        }
        if (p === '') {
            return null;
        }
    }
}

export function markProvenance(node, ptr, ctx) {
    const index = fileOf(ptr, ctx);
    if (index === null) {
        return;
    }
    node.dataset.file = String(index);
    const region = ctx.regions[ptr];
    if (region && region.length > 1) {
        addTitle(node, 'merged from:\n' + region.map((i) => ctx.files[i]).join('\n'));
    } else {
        addTitle(node, ctx.files[index]);
    }
}

// the messages of the errors at `ptr` or under it; at `ptr` only when `exact`
export function errorsAt(ptr, ctx, exact = false) {
    const found = [];
    for (const error of ctx.errors) {
        const where = error.path;
        if (where && (where === ptr || (!exact && where.startsWith(`${ptr}/`)))) {
            found.push(error.message);
        }
    }
    return found;
}

// the line of the message list for `error`: the pointer, the message, and the file
// that holds the pointer in a spec with included files
export function errorText(error, ctx) {
    const index = error.path ? fileOf(error.path, ctx) : null;
    const file = index !== null && ctx.files.length > 1 ? ` (${ctx.files[index]})` : '';
    return (error.path ? `${error.path}: ` : '') + error.message + file;
}

export function markErrors(node, ptr, ctx, exact = false) {
    const found = errorsAt(ptr, ctx, exact);
    if (found.length) {
        node.classList.add('invalid');
        addTitle(node, found.join('\n'));
    }
}

// %% sections and grids

// the keys of `by_source` in the tree; empty for a spec without the mapping
export function sourceKeys(ctx) {
    const mapping = ctx.tree.by_source;
    return isObject(mapping) ? Object.keys(mapping) : [];
}

// the key of the entry for the open source: the source id, else the source name
export function openSourceKey(keys, radio) {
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

// The source shown in every per-source section: `ctx.view.sourceKey` while that key
// is in `by_source`, else the key of the open source, else the first key; null
// for a spec without a key.
export function currentSource(ctx) {
    const keys = sourceKeys(ctx);
    if (keys.includes(ctx.view.sourceKey)) {
        return ctx.view.sourceKey;
    }
    const open = openSourceKey(keys, ctx.radio);
    return open !== null ? open : keys.length ? keys[0] : null;
}

// the pointer of the value of `section`: the field of the `by_source` entry for
// `key` (the current source by default) for a per-source section, else the
// top-level field; null for a per-source section of a spec without a key
export function sectionPointer(section, ctx, key = currentSource(ctx)) {
    if (!section.per_source) {
        return pointer([section.name]);
    }
    return key === null ? null : pointer(['by_source', key, section.name]);
}

// the pointers of the values of `section` for every source
export function sectionPointers(section, ctx) {
    if (!section.per_source) {
        return [pointer([section.name])];
    }
    return sourceKeys(ctx).map((key) => sectionPointer(section, ctx, key));
}

// One tab per key of `by_source`, the key of the open source first. A click
// selects the source shown in every per-source section.
function sourceSelector(section, ctx) {
    const keys = sourceKeys(ctx);
    const open = openSourceKey(keys, ctx.radio);
    const ordered = open === null ? keys : [open, ...keys.filter((k) => k !== open)];
    const current = currentSource(ctx);
    const row = el('div', 'source-select');
    const tabs = el('div', 'source-tabs');
    tabs.setAttribute('role', 'tablist');
    tabs.setAttribute('aria-label', 'source');
    row.append(el('span', 'source-label', 'source'), tabs);
    markErrors(row, pointer(['by_source']), ctx, true);
    for (const key of ordered) {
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
        markProvenance(tab, pointer(['by_source', key]), ctx);
        markErrors(tab, pointer(['by_source', key]), ctx, true);
        markErrors(tab, sectionPointer(section, ctx, key), ctx);
        tab.addEventListener('click', () => {
            ctx.view.sourceKey = key;
            ctx.render();
        });
        tabs.append(tab);
    }
    if (open === null && ctx.radio && ctx.radio.source_id) {
        const names = [ctx.radio.source_id, ctx.radio.source_name].filter(Boolean).join(' / ');
        row.append(el('span', 'note warn', `no entry for the open source (${names})`));
    }
    return row;
}

// the heading of `section` with the Revert button and the marks of the section
// value, and the source selector of a per-source section
export function sectionShell(section, ctx) {
    const wrap = el('section', 'spec-section');
    const header = el('header', 'section-header');
    const ptr = sectionPointer(section, ctx);
    header.append(el('h2', '', section.name));
    // the server lists a per-source section as changed when the value for any
    // source differs, and a revert restores the value for every source
    if (ctx.changed.has(section.name) && ctx.editable) {
        const revert = el('button', 'revert-button button outline', 'Revert');
        revert.type = 'button';
        revert.title = section.per_source
            ? 'discard the edits to this section since the last apply, for every source'
            : 'discard the edits to this section since the last apply';
        revert.disabled = ctx.busy;
        revert.addEventListener('click', () => ctx.revert(section.name));
        header.append(revert);
    }
    if (section.read_only) {
        header.append(lockIcon(), el('span', 'note', 'read-only'));
    }
    addTitle(header, fieldTip(section.field));
    if (ptr !== null) {
        markProvenance(header, ptr, ctx);
        markErrors(header, ptr, ctx);
    }
    wrap.append(header);
    if (section.per_source) {
        wrap.append(sourceSelector(section, ctx));
    }
    return wrap;
}

// One table: the rows of `fields` grouped by owner under a heading row with the
// class name, and one value column per entry of `columns` ({pointer, label, span, capture,
// removable}); a column with `span` > 1 has one sub-column per port, which the
// split per-port fields of a capture occupy one cell each. `options.heads` adds
// the column heading row, `options.add` a trailing column with an add button,
// and `options.single` the class of a one-column grid.
export function renderGrid(fields, columns, ctx, options = {}) {
    const table = el('table', 'spec-grid');
    if (options.single) {
        table.classList.add('single');
    }
    const rows = fieldRows(fields);
    if (options.heads) {
        const thead = el('thead');
        const tr = el('tr');
        tr.append(el('th', 'field-name'));
        for (const column of columns) {
            const th = el('th', 'column-head');
            th.colSpan = column.span || 1;
            th.append(el('span', 'column-label', column.label));
            if (column.capture) {
                th.append(portStepper(column, ctx));
            }
            markProvenance(th, column.pointer, ctx);
            markErrors(th, column.pointer, ctx);
            if (column.removable) {
                th.append(iconButton('×', `remove ${column.label}`, () => {
                    ctx.send([{ pointer: column.pointer, op: 'delete' }]);
                }, 'remove'));
            }
            tr.append(th);
        }
        if (options.add) {
            const th = el('th', 'column-add');
            th.append(iconButton('+', options.addTitle || 'add an entry', options.add, 'add'));
            tr.append(th);
        }
        thead.append(tr);
        table.append(thead);
    }
    const tbody = el('tbody');
    rows.forEach((row, index) => {
        if (index === 0 || rows[index - 1].owner !== row.owner) {
            // the heading row of a group; the cell under each column keeps the
            // provenance bar of the column unbroken
            const head = el('tr', 'group-start group-head');
            const th = el('th', 'group-label');
            th.append(el('span', 'group-name', shortName(row.owner)));
            th.title = row.owner;
            head.append(th);
            for (const column of columns) {
                const td = el('td', 'group-fill');
                td.colSpan = column.span || 1;
                const file = fileOf(column.pointer, ctx);
                if (file !== null) {
                    td.dataset.file = String(file);
                }
                head.append(td);
            }
            if (options.add) {
                head.append(el('td', 'column-add'));
            }
            tbody.append(head);
        }
        const tr = el('tr');
        const name = el('th', 'field-name');
        name.style.paddingLeft = `${0.5 + row.depth}rem`;
        name.append(document.createTextNode(row.field.name));
        if (row.field.units) {
            name.append(el('span', 'units', row.field.units));
        }
        if (row.field.required) {
            name.classList.add('required');
        }
        addTitle(name, fieldTip(row.field));
        if (row.field.per_port && row.field.name !== 'port' && columns.some((c) => c.capture)) {
            name.append(rowToggle(row.field, row, columns, ctx));
        }
        tr.append(name);
        for (const column of columns) {
            const ptr = column.pointer + pointer(row.path);
            const span = column.span || 1;
            if (row.container) {
                const td = el('td', 'container');
                td.colSpan = span;
                markProvenance(td, ptr, ctx);
                markErrors(td, ptr, ctx);
                tr.append(td);
            } else if (row.field.per_port && column.capture) {
                tr.append(...perPortCells(row.field, ptr, ctx, column));
            } else {
                const custom = row.depth === 0 && options.controls
                    ? options.controls[row.field.name] || null
                    : null;
                const td = valueCell(row.field, ptr, ctx, custom);
                td.colSpan = span;
                tr.append(td);
            }
        }
        if (options.add) {
            tr.append(el('td', 'column-add'));
        }
        tbody.append(tr);
    });
    table.append(tbody);
    return table;
}

// the classes, color, and tooltips of a value cell at `ptr`
function decorateCell(td, ptr, ctx) {
    const value = valueAt(ctx.tree, ptr);
    const present = value !== undefined;
    if (!present) {
        td.classList.add('default');
    }
    if (ctx.review.has(ptr)) {
        td.classList.add('review');
        addTitle(td, 'resized to the port count; check the values');
    }
    markProvenance(td, ptr, ctx);
    markErrors(td, ptr, ctx);
    return { value, present };
}

// `custom` replaces the default control with `custom(field, ptr, value, present, ctx)`
export function valueCell(field, ptr, ctx, custom = null) {
    const td = el('td', 'value');
    const { value, present } = decorateCell(td, ptr, ctx);
    if (custom) {
        td.append(custom(field, ptr, value, present, ctx));
    } else if (isReadOnly(field)) {
        td.classList.add('read-only');
        td.append(readOnlyValue(present ? value : field.default));
    } else {
        td.append(control(field, ptr, value, present, ctx));
    }
    return td;
}

// One line of JSON with the lock mark, at the height of an input. The tooltip has
// the indented JSON, and a click on a value of more than 48 characters shows the
// indented JSON in the cell.
function readOnlyValue(value) {
    const shown = value === undefined ? null : value;
    const line = Array.isArray(shown) || isObject(shown) ? flowText(shown) : String(shown);
    const full = JSON.stringify(shown, null, 1);
    const box = el('div', 'read-only-value');
    const text = el('span', 'read-only-text', line);
    box.append(lockIcon(), text);
    box.title = `${full}\nread-only: edited in the file`;
    if (line.length > 48) {
        box.classList.add('expandable');
        box.tabIndex = 0;
        const toggle = () => {
            const expanded = box.classList.toggle('expanded');
            text.textContent = expanded ? full : line;
        };
        box.addEventListener('click', toggle);
        box.addEventListener('keydown', (event) => {
            if (event.key === 'Enter' || event.key === ' ') {
                event.preventDefault();
                toggle();
            }
        });
    }
    return box;
}

// the placeholder of an empty control: the default of `field`, `null` for a default
// of None
function defaultText(field) {
    if (field.required) {
        return 'required';
    }
    if (field.default === null) {
        return 'null';
    }
    return field.default === '' ? '""' : displayText(field.default, field);
}

export function textInput(ptr, text) {
    const input = el('input', 'text-input');
    input.type = 'text';
    input.spellcheck = false;
    input.dataset.pointer = ptr;
    input.value = text;
    input.dataset.initial = text;
    input.addEventListener('keydown', (event) => {
        if (event.key === 'Enter') {
            input.blur();
        }
    });
    return input;
}

// the input or select of a scalar or list field, sending on change
function control(field, ptr, value, present, ctx) {
    const shown = present ? value : field.default;
    if (field.kind === 'literal' || field.kind === 'boolean') {
        const choices = field.kind === 'boolean' ? [true, false] : field.choices;
        const select = el('select', 'text-input');
        select.dataset.pointer = ptr;
        const index = choices.findIndex((c) => c === shown);
        if (field.optional || index < 0) {
            const none = el('option', '', field.required ? '' : 'null');
            none.value = '';
            select.append(none);
        }
        choices.forEach((choice, i) => {
            const option = el('option', '', String(choice));
            option.value = String(i);
            select.append(option);
        });
        select.value = index < 0 ? '' : String(index);
        select.addEventListener('change', () => {
            if (select.value === '') {
                commit(field, ptr, present, '', ctx);
            } else {
                const text = scalarText(choices[Number(select.value)], field.kind);
                ctx.send([setEdit(ptr, text, ctx)]);
            }
        });
        return select;
    }
    const input = textInput(ptr, present ? displayText(value, field) : '');
    input.placeholder = defaultText(field);
    input.addEventListener('change', () => commit(field, ptr, present, input.value, ctx));
    return input;
}

// the `ports N` stepper of a capture column; the port count is at least 1
function portStepper(column, ctx) {
    const ports = column.span || 1;
    const box = el('span', 'stepper');
    const minus = iconButton('−', 'remove the last port', () => {
        resizePorts(column.capture, ports - 1, ctx);
    }, 'step');
    minus.disabled = ports <= 1;
    const plus = iconButton('+', 'add a port', () => {
        resizePorts(column.capture, ports + 1, ctx);
    }, 'step');
    box.append(minus, el('span', 'stepper-label', `ports ${ports}`), plus);
    return box;
}

// The toggle of a per-port row acts on every capture column at once. A click
// splits each tied capture (N copies of its value or the schema default, N its
// port count) while any capture is tied; otherwise it ties every capture to its
// first value. The row is `split` when every capture holds a list, `mixed` when
// some do.
function rowToggle(field, row, columns, ctx) {
    const targets = columns.filter((c) => c.capture).map((c) => {
        const ptr = c.pointer + pointer(row.path);
        return { ptr, value: valueAt(ctx.tree, ptr), ports: c.span || 1 };
    });
    const lists = targets.filter((t) => Array.isArray(t.value)).length;
    const state = lists === 0 ? 'tied' : lists === targets.length ? 'split' : 'mixed';
    const button = el('button', 'link-toggle', '\u{1F517}');
    button.type = 'button';
    button.classList.toggle('split', state === 'split');
    button.classList.toggle('mixed', state === 'mixed');
    button.title = state === 'tied'
        ? 'one value for every port; click for one value per port'
        : state === 'split'
            ? 'one value per port; click for one value for every port'
            : 'mixed: click for one value per port';
    button.addEventListener('click', () => {
        const edits = [];
        for (const t of targets) {
            if (state === 'split') {
                edits.push(setEdit(t.ptr, scalarText(t.value[0], field.kind), ctx));
            } else if (!Array.isArray(t.value)) {
                const one = t.value === undefined ? field.default : t.value;
                edits.push(setEdit(t.ptr, flowText(Array(t.ports).fill(one), field.kind), ctx));
            }
        }
        if (edits.length) {
            ctx.send(edits);
        }
    });
    return button;
}

// The cells of a per-port field in the sub-columns of a capture: one spanning
// cell for a tied value (a scalar or an absent key), one cell per port for a split
// value (a list). The `port` field is split by its own length.
function perPortCells(field, ptr, ctx, column) {
    const ports = column.span || 1;
    const value = valueAt(ctx.tree, ptr);
    if (!Array.isArray(value)) {
        const td = valueCell(field, ptr, ctx);
        td.colSpan = ports;
        return [td];
    }
    const mismatch = value.length !== ports;
    const cells = [];
    for (let k = 0; k < ports; k += 1) {
        const elementPtr = child(ptr, k);
        const td = el('td', k === 0 ? 'value sub' : 'value sub inner');
        if (k === 0) {
            markProvenance(td, ptr, ctx);
        }
        markErrors(td, elementPtr, ctx);
        markErrors(td, ptr, ctx, true);
        if (mismatch) {
            td.classList.add('review');
            addTitle(td, `${value.length} values for ${ports} ports`);
        } else if (ctx.review.has(ptr)) {
            td.classList.add('review');
            addTitle(td, 'resized to the port count; check the values');
        }
        const input = textInput(elementPtr, k < value.length ? String(value[k]) : '');
        input.addEventListener('change', () => {
            const t = input.value.trim();
            const text = t === '' ? 'null' : typedText(field, t);
            if (k < value.length) {
                ctx.send([{ pointer: elementPtr, op: 'set', value_text: text }]);
            } else {
                // the server sets an existing element only, so a value past the end
                // of the list rewrites the list padded with null up to that index
                const padded = [...value, ...Array(k + 1 - value.length).fill(null)];
                const items = padded.map((v, j) => (j === k ? text : scalarText(v, field.kind)));
                ctx.send([setEdit(ptr, `[${items.join(', ')}]`, ctx)]);
            }
        });
        td.append(input);
        cells.push(td);
    }
    return cells;
}

export function entryHeader(ptr, label, ctx, onRemove) {
    const head = el('div', 'entry-header');
    head.append(el('span', 'entry-label', label));
    markProvenance(head, ptr, ctx);
    markErrors(head, ptr, ctx);
    if (onRemove) {
        head.append(iconButton('×', `remove ${label}`, onRemove, 'remove'));
    }
    return head;
}
