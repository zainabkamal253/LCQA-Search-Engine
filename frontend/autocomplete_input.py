"""
Real-time autocomplete search input using Streamlit Custom Components v2.

This module defines a custom bidirectional input component that:
1. Detects typing via JavaScript `input` events with a 150 ms debounce.
2. Caches recent prefix suggestions in the browser (invalidated when the
   backend lexicon term_count changes) to serve backspaces/re-typed prefixes
   without extra Streamlit reruns.
3. Skips unnecessary reruns when there is no active trailing word prefix.
4. Renders a dropdown suggestion list directly below the search input and
   avoids redundant DOM updates when visible suggestions have not changed.
5. Replaces only the current (last) word when a suggestion is clicked,
   preserving any earlier words in a multi-word query.
6. Sends a single atomic state update when Enter is pressed to trigger search.
"""

from __future__ import annotations

import streamlit as st

COMPONENT_NAME = "lcqa_autocomplete_input"

_HTML = """
<div class="lcqa-ac-wrapper">
    <label class="lcqa-ac-label" for="lcqa-ac-input"></label>
    <div class="lcqa-ac-input-box">
        <input
            id="lcqa-ac-input"
            class="lcqa-ac-input"
            type="text"
            autocomplete="off"
            spellcheck="false"
            aria-autocomplete="list"
            aria-controls="lcqa-ac-listbox"
            aria-expanded="false"
        />
        <button
            type="button"
            class="lcqa-ac-clear"
            title="Clear search"
            aria-label="Clear search"
            hidden
        >&times;</button>
    </div>
    <div
        id="lcqa-ac-listbox"
        class="lcqa-ac-dropdown"
        role="listbox"
        aria-label="Search suggestions"
        hidden
    ></div>
</div>
"""

_CSS = """
.lcqa-ac-wrapper {
    position: relative;
    width: 100%;
    font-family: var(--st-font, system-ui, -apple-system, sans-serif);
    color: var(--st-text-color, #1f2937);
    box-sizing: border-box;
}

.lcqa-ac-label {
    display: block;
    font-size: 0.875rem;
    font-weight: 400;
    margin-bottom: 0.35rem;
    color: var(--st-text-color, #1f2937);
}

.lcqa-ac-input-box {
    position: relative;
    display: flex;
    align-items: center;
    width: 100%;
}

.lcqa-ac-input {
    width: 100%;
    box-sizing: border-box;
    padding: 0.55rem 2.25rem 0.55rem 0.75rem;
    font-size: 0.95rem;
    line-height: 1.4;
    font-family: inherit;
    color: var(--st-text-color, #1f2937);
    background-color: var(--st-secondary-background-color, #f0f2f6);
    border: 1px solid var(--st-border-color, rgba(128, 128, 128, 0.3));
    border-radius: 0.5rem;
    outline: none;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}

.lcqa-ac-input:focus {
    border-color: var(--st-primary-color, #1F4D3A);
    box-shadow: 0 0 0 1px var(--st-primary-color, #1F4D3A);
}

.lcqa-ac-clear {
    position: absolute;
    right: 0.5rem;
    background: transparent;
    border: none;
    color: var(--st-text-color, #6b7280);
    opacity: 0.65;
    font-size: 1.15rem;
    line-height: 1;
    cursor: pointer;
    padding: 0.2rem 0.35rem;
    border-radius: 0.25rem;
}

.lcqa-ac-clear:hover {
    opacity: 1;
}

.lcqa-ac-dropdown {
    margin-top: 0.25rem;
    width: 100%;
    box-sizing: border-box;
    background-color: var(--st-background-color, #ffffff);
    border: 1px solid var(--st-border-color, rgba(128, 128, 128, 0.3));
    border-radius: 0.5rem;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.12);
    overflow: hidden;
}

.lcqa-ac-item {
    display: flex;
    align-items: center;
    width: 100%;
    text-align: left;
    padding: 0.55rem 0.8rem;
    border: none;
    border-bottom: 1px solid var(--st-border-color, rgba(128, 128, 128, 0.14));
    background: transparent;
    color: var(--st-text-color, #1f2937);
    font-family: inherit;
    font-size: 0.93rem;
    cursor: pointer;
}

.lcqa-ac-item:last-child {
    border-bottom: none;
}

.lcqa-ac-item:hover,
.lcqa-ac-item.is-active {
    background-color: var(--st-secondary-background-color, #f0f2f6);
}

.lcqa-ac-prefix {
    font-weight: 700;
    color: var(--st-primary-color, #1F4D3A);
}

.lcqa-ac-hint {
    margin-left: auto;
    font-size: 0.75rem;
    opacity: 0.55;
}
"""

_JS = """
const instanceStates = new WeakMap();
const DEBOUNCE_MS = 150;
const MAX_CACHE_ENTRIES = 200;

function replaceLastWord(text, suggestion) {
    if (/[a-zA-Z]+$/.test(text)) {
        return text.replace(/[a-zA-Z]+$/, suggestion);
    }
    const trimmed = text.trimEnd();
    return trimmed ? `${trimmed} ${suggestion}` : suggestion;
}

function getLastWordPrefix(text) {
    const match = text.match(/[a-zA-Z]+$/);
    return match ? match[0] : "";
}

function getVisibleSuggestions(state, prefix) {
    if (!prefix || !Array.isArray(state.suggestions) || state.suggestions.length === 0) {
        return [];
    }
    const lower = prefix.toLowerCase();
    return state.suggestions.filter((w) => w.toLowerCase().startsWith(lower));
}

function renderDropdown(state) {
    const { input, dropdown, dropdownOpen, activeIndex } = state;
    const prefix = getLastWordPrefix(input.value);
    const visible = dropdownOpen ? getVisibleSuggestions(state, prefix) : [];
    const shouldShow = visible.length > 0;
    const renderKey = shouldShow
        ? `${prefix}|${activeIndex}|${visible.join(",")}`
        : "hidden";

    if (renderKey === state.lastRenderKey) {
        return;
    }
    state.lastRenderKey = renderKey;
    dropdown.textContent = "";

    if (!shouldShow) {
        dropdown.hidden = true;
        input.setAttribute("aria-expanded", "false");
        return;
    }

    visible.forEach((word, index) => {
        const item = document.createElement("button");
        item.type = "button";
        item.className = "lcqa-ac-item" + (index === activeIndex ? " is-active" : "");
        item.setAttribute("role", "option");
        item.setAttribute("aria-selected", index === activeIndex ? "true" : "false");

        const beforeLastWord = input.value.replace(/[a-zA-Z]+$/, "");
        if (beforeLastWord) {
            const leadingSpan = document.createElement("span");
            leadingSpan.style.whiteSpace = "pre";
            leadingSpan.textContent = beforeLastWord;
            item.appendChild(leadingSpan);
        }

        const prefixSpan = document.createElement("span");
        prefixSpan.className = "lcqa-ac-prefix";
        prefixSpan.textContent = word.slice(0, prefix.length);

        const restSpan = document.createElement("span");
        restSpan.textContent = word.slice(prefix.length);

        item.appendChild(prefixSpan);
        item.appendChild(restSpan);

        const hint = document.createElement("span");
        hint.className = "lcqa-ac-hint";
        hint.textContent = "Complete";
        item.appendChild(hint);

        // Keep input focused when clicking a suggestion so blur does not fire first.
        item.addEventListener("mousedown", (e) => {
            e.preventDefault();
        });

        item.addEventListener("click", () => {
            applySuggestion(state, word);
        });

        dropdown.appendChild(item);
    });

    dropdown.hidden = false;
    input.setAttribute("aria-expanded", "true");
}

function updateClearButton(state) {
    const shouldHide = state.input.value.length === 0;
    if (state.clearBtn.hidden !== shouldHide) {
        state.clearBtn.hidden = shouldHide;
    }
}

function commitState(state, value, submitIncrement = false) {
    if (submitIncrement) {
        state.submitSeq += 1;
    }
    state.lastSentQuery = value;
    state.lastSentCacheVersion = state.cacheVersion;
    state.setStateValue("input_state", {
        query: value,
        submit_seq: state.submitSeq,
    });
}

function cachePrefixSuggestions(state, queryText, suggestions) {
    const prefix = getLastWordPrefix(queryText).toLowerCase();
    if (!prefix || !Array.isArray(suggestions)) {
        return;
    }
    if (state.prefixCache.has(prefix)) {
        state.prefixCache.delete(prefix);
    } else if (state.prefixCache.size >= MAX_CACHE_ENTRIES) {
        const oldestKey = state.prefixCache.keys().next().value;
        state.prefixCache.delete(oldestKey);
    }
    state.prefixCache.set(prefix, suggestions);
}

function applySuggestion(state, suggestion) {
    if (state.debounceTimer) {
        clearTimeout(state.debounceTimer);
        state.debounceTimer = null;
    }

    const updated = replaceLastWord(state.input.value, suggestion);
    state.input.value = updated;
    state.dropdownOpen = false;
    state.activeIndex = -1;
    updateClearButton(state);
    renderDropdown(state);

    state.input.focus();
    state.input.setSelectionRange(updated.length, updated.length);
    if (updated !== state.lastSentQuery) {
        commitState(state, updated, false);
    }
}

export default function (component) {
    const { setStateValue, parentElement, data } = component;

    const label = parentElement.querySelector(".lcqa-ac-label");
    const input = parentElement.querySelector(".lcqa-ac-input");
    const clearBtn = parentElement.querySelector(".lcqa-ac-clear");
    const dropdown = parentElement.querySelector(".lcqa-ac-dropdown");

    if (!input || !dropdown || !label || !clearBtn) {
        return;
    }

    const payload = data || {};
    if (label.textContent !== (payload.label || "")) {
        label.textContent = payload.label || "";
    }
    if (input.placeholder !== (payload.placeholder || "")) {
        input.placeholder = payload.placeholder || "";
    }

    let state = instanceStates.get(parentElement);

    if (!state) {
        state = {
            input,
            clearBtn,
            dropdown,
            setStateValue,
            debounceTimer: null,
            lastSentQuery: payload.query ?? "",
            submitSeq: payload.submit_seq ?? 0,
            dropdownOpen: false,
            activeIndex: -1,
            suggestions: payload.suggestions || [],
            prefixCache: new Map(),
            cacheVersion: payload.cache_version ?? 0,
            lastSentCacheVersion: payload.cache_version ?? 0,
            lastRenderKey: "",
        };
        instanceStates.set(parentElement, state);

        cachePrefixSuggestions(state, payload.query ?? "", state.suggestions);
        input.value = payload.query ?? "";
        updateClearButton(state);

        input.addEventListener("input", () => {
            const value = input.value;
            updateClearButton(state);
            state.activeIndex = -1;

            const prefix = getLastWordPrefix(value).toLowerCase();
            if (!prefix) {
                if (state.debounceTimer) {
                    clearTimeout(state.debounceTimer);
                    state.debounceTimer = null;
                }
                state.dropdownOpen = false;
                renderDropdown(state);
                return;
            }

            state.dropdownOpen = true;

            if (state.prefixCache.has(prefix)) {
                if (state.debounceTimer) {
                    clearTimeout(state.debounceTimer);
                    state.debounceTimer = null;
                }
                state.suggestions = state.prefixCache.get(prefix);
                renderDropdown(state);
                return;
            }

            renderDropdown(state);

            if (state.debounceTimer) {
                clearTimeout(state.debounceTimer);
            }

            state.debounceTimer = setTimeout(() => {
                state.debounceTimer = null;
                if (
                    input.value !== state.lastSentQuery ||
                    state.lastSentCacheVersion !== state.cacheVersion
                ) {
                    commitState(state, input.value, false);
                }
            }, DEBOUNCE_MS);
        });

        input.addEventListener("keydown", (e) => {
            const visible = state.dropdownOpen
                ? getVisibleSuggestions(state, getLastWordPrefix(input.value))
                : [];
            const isOpen = visible.length > 0;

            if (e.key === "ArrowDown" && isOpen) {
                e.preventDefault();
                state.activeIndex = (state.activeIndex + 1) % visible.length;
                renderDropdown(state);
                return;
            }

            if (e.key === "ArrowUp" && isOpen) {
                e.preventDefault();
                state.activeIndex =
                    state.activeIndex <= 0 ? visible.length - 1 : state.activeIndex - 1;
                renderDropdown(state);
                return;
            }

            if (e.key === "Tab" && isOpen) {
                e.preventDefault();
                const idx = state.activeIndex >= 0 ? state.activeIndex : 0;
                applySuggestion(state, visible[idx]);
                return;
            }

            if (e.key === "Escape" && state.dropdownOpen) {
                e.preventDefault();
                state.dropdownOpen = false;
                state.activeIndex = -1;
                renderDropdown(state);
                return;
            }

            if (e.key === "Enter") {
                e.preventDefault();
                if (isOpen && state.activeIndex >= 0) {
                    applySuggestion(state, visible[state.activeIndex]);
                    return;
                }

                if (state.debounceTimer) {
                    clearTimeout(state.debounceTimer);
                    state.debounceTimer = null;
                }

                state.dropdownOpen = false;
                state.activeIndex = -1;
                renderDropdown(state);

                commitState(state, input.value, true);
            }
        });

        input.addEventListener("blur", () => {
            if (state.debounceTimer) {
                clearTimeout(state.debounceTimer);
                state.debounceTimer = null;
            }

            state.dropdownOpen = false;
            state.activeIndex = -1;
            renderDropdown(state);

            if (input.value !== state.lastSentQuery) {
                commitState(state, input.value, false);
            }
        });

        clearBtn.addEventListener("mousedown", (e) => {
            e.preventDefault();
        });

        clearBtn.addEventListener("click", () => {
            if (state.debounceTimer) {
                clearTimeout(state.debounceTimer);
                state.debounceTimer = null;
            }
            input.value = "";
            state.dropdownOpen = false;
            state.activeIndex = -1;
            updateClearButton(state);
            renderDropdown(state);
            input.focus();
            if (state.lastSentQuery !== "") {
                commitState(state, "", false);
            }
        });
    } else {
        // Keep callback references fresh across Streamlit reruns.
        state.setStateValue = setStateValue;

        const nextVersion = payload.cache_version ?? 0;
        if (state.cacheVersion !== nextVersion) {
            state.prefixCache.clear();
            state.cacheVersion = nextVersion;
        }

        const serverQuery = payload.query ?? "";
        cachePrefixSuggestions(state, serverQuery, payload.suggestions);

        const activePrefix = getLastWordPrefix(input.value).toLowerCase();
        if (activePrefix && state.prefixCache.has(activePrefix)) {
            state.suggestions = state.prefixCache.get(activePrefix);
        } else {
            state.suggestions = payload.suggestions || [];
        }

        const isFocused = parentElement.activeElement === input;
        if (!isFocused && serverQuery !== state.lastSentQuery && input.value !== serverQuery) {
            input.value = serverQuery;
            state.lastSentQuery = serverQuery;
            updateClearButton(state);
        }
    }

    renderDropdown(state);
}
"""

_autocomplete_component = st.components.v2.component(
    COMPONENT_NAME,
    html=_HTML,
    css=_CSS,
    js=_JS,
)


def autocomplete_search_input(
    label: str,
    *,
    suggestions: list[str] | None = None,
    placeholder: str = "",
    default: str = "",
    cache_version: int = 0,
    key: str = "lcqa_query_component",
) -> tuple[str, int]:
    """
    Render the real-time autocomplete search input and return `(query, submit_seq)`.

    Parameters
    ----------
    label : str
        Field label displayed above the input box.
    suggestions : list[str] or None
        Current list of 3-5 autocomplete word suggestions for the active prefix.
    placeholder : str
        Placeholder text shown when the input is empty.
    default : str
        Initial query value if no state exists yet.
    cache_version : int
        Lexicon version (such as `autocomplete.term_count`) used to invalidate
        the browser-side prefix cache when new terms are added.
    key : str
        Unique Streamlit widget key for the component instance.
    """

    component_state = st.session_state.get(key, {})
    input_state = component_state.get("input_state")
    if not isinstance(input_state, dict):
        input_state = {"query": default, "submit_seq": 0}

    current_query = str(input_state.get("query", default))
    current_submit_seq = int(input_state.get("submit_seq", 0))

    result = _autocomplete_component(
        data={
            "label": label,
            "placeholder": placeholder,
            "query": current_query,
            "submit_seq": current_submit_seq,
            "cache_version": cache_version,
            "suggestions": suggestions or [],
        },
        default={"input_state": {"query": current_query, "submit_seq": current_submit_seq}},
        key=key,
        on_input_state_change=lambda: None,
    )

    res_state = result.get("input_state")
    if isinstance(res_state, dict):
        return str(res_state.get("query", current_query)), int(
            res_state.get("submit_seq", current_submit_seq)
        )

    return current_query, current_submit_seq
