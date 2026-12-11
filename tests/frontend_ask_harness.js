// Run the actual template script offline. Any HTML parsing sink fails the test.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

class TextNode {
    constructor(text) { this.textContent = String(text); }
}

class Element {
    constructor(tag) {
        this.tagName = tag.toUpperCase();
        this.children = [];
        this.events = {};
    }
    appendChild(child) { this.children.push(child); return child; }
    replaceChildren(...children) { this.children = children; }
    set textContent(text) { this.children = [new TextNode(text)]; }
    get textContent() { return this.children.map(child => child.textContent).join(''); }
    set innerHTML(_) { assert.fail('Unsafe innerHTML sink'); }
    set outerHTML(_) { assert.fail('Unsafe outerHTML sink'); }
    insertAdjacentHTML() { assert.fail('Unsafe insertAdjacentHTML sink'); }
    addEventListener(event, handler) { this.events[event] = handler; }
    remove() { this.removed = true; }
}

function displayText(node) {
    if (node instanceof TextNode) return node.textContent;
    if (node.tagName === 'BR') return '\n';
    return node.children.map(displayText).join('');
}

function codeNodes(node) {
    if (node instanceof TextNode) return [];
    return (node.tagName === 'CODE' ? [node] : []).concat(node.children.flatMap(codeNodes));
}

function assertSafeTree(node) {
    if (node instanceof TextNode) return;
    assert(['DIV', 'BR', 'PRE', 'CODE', 'STRONG', 'LI', 'SPAN', 'BUTTON'].includes(node.tagName),
        'Untrusted content created a tag: ' + node.tagName);
    for (const child of node.children) assertSafeTree(child);
}

function expectedBotText(text) {
    return text.split(/```/).map((part, index) => index % 2 ? part.replace(/^python\r?\n/, '') : part).join('');
}

async function main() {
    const input = JSON.parse(fs.readFileSync(0, 'utf8'));
    const template = fs.readFileSync(path.join(__dirname, '../templates/index.html'), 'utf8');
    const scripts = [...template.matchAll(/<script>([\s\S]*?)<\/script>/g)];
    const script = scripts[scripts.length - 1][1];
    const elements = Object.fromEntries(
        ['conversation-list', 'messages', 'new-conversation', 'question-form', 'question',
         'reset-button', 'exit-button', '.buttons'].map(id => [id, new Element('div')]));
    const question = input.question ?? 'Frogger?';
    elements.question.value = question;
    const highlighted = [];
    const requests = [];
    const conversationId = '<img src=x onerror="globalThis.xss=1">';
    const context = {
        conversationList: [conversationId], currentConversation: null,
        document: {
            getElementById: id => elements[id],
            querySelector: id => elements[id],
            createElement: tag => new Element(tag),
            createTextNode: text => new TextNode(text),
        },
        fetch: async (url, options) => {
            requests.push({url, options});
            return { status: input.status, ok: input.status === 200, json: async () => input.body };
        },
    };
    context.window = context;
    if (input.highlight !== false) {
        context.hljs = { highlightElement: code => {
            assert.equal(code.tagName, 'CODE');
            assert(code.children.every(child => child instanceof TextNode));
            highlighted.push(code);
        }};
    }
    vm.runInNewContext(script, context);
    context.onload();
    assert.equal(displayText(elements['conversation-list']), 'Konwersacja ' + conversationId + 'Usuń');

    if (input.scenario === 'history') {
        await context.loadConversation(conversationId);
        assert.equal(requests[0].url, '/load_conversation');
        const messages = elements.messages.children;
        assert.equal(messages.length, input.body.messages.length * 2);
        input.body.messages.forEach((message, index) => {
            assert.equal(displayText(messages[index * 2]), 'Ty: ' + message.user);
            assert.equal(displayText(messages[index * 2 + 1]), expectedBotText(message.bot));
        });
    } else if (input.scenario === 'exit') {
        await elements['exit-button'].events.click();
        assert.equal(requests[0].url, '/exit');
        const message = elements.messages.children[0];
        assert.equal(message.children[0].tagName, 'STRONG');
        assert.equal(displayText(message), input.body.message +
            '\nLiczba konwersacji: ' + input.body.conversation_count +
            '\nLiczba zadanych pytań: ' + input.body.questions_asked +
            '\nSaldo OpenAI: ' + input.body.openai_balance);
    } else {
        await elements['question-form'].events.submit({ preventDefault: () => {} });
        assert.equal(requests[0].url, '/ask');
        assert.equal(requests[0].options.method, 'POST');
        assert.equal(new URLSearchParams(requests[0].options.body).get('question'), question);
        const messages = elements.messages.children;
        assert.equal(messages.length, 2);
        assert.equal(messages[0].className, 'user-message');
        assert.equal(displayText(messages[0]), 'Ty: ' + question);
        assert.equal(messages[1].className, 'bot-message');
        assert.equal(displayText(messages[1]), expectedBotText(input.body.answer));
    }
    assert.equal(requests.length, 1);
    assertSafeTree(elements.messages);
    assertSafeTree(elements['conversation-list']);
    const codes = codeNodes(elements.messages);
    assert.equal(highlighted.length, input.highlight === false ? 0 : codes.length);
    codes.forEach(code => assert.equal(code.className, 'language-python'));
    if (input.codes) assert.deepEqual(codes.map(code => code.textContent), input.codes);
    assert.equal(context.xss, undefined);
}

main().catch(error => { console.error(error); process.exitCode = 1; });
