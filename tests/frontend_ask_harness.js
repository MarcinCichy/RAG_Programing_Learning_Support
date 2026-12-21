// Actual production script; fake DOM rejects every HTML parsing sink. No network or browser dependency.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

class TextNode { constructor(text) { this.textContent = String(text); } }
const nodes = [];
class Element {
    constructor(tag) {
        this.tagName = tag.toUpperCase(); this.children = []; this.events = {};
        this.dataset = {}; this.style = {}; this.attributes = {}; this.className = '';
        this.classList = {
            add: name => { this.className = [...new Set(this.className.split(' ').concat(name))].filter(Boolean).join(' '); },
            remove: name => { this.className = this.className.split(' ').filter(part => part !== name).join(' '); },
            toggle: name => { const present = this.className.split(' ').includes(name); this.classList[present ? 'remove' : 'add'](name); return !present; },
        };
        nodes.push(this);
    }
    appendChild(child) { this.children.push(child); return child; }
    replaceChildren(...children) { this.children = children; }
    set textContent(text) { this.children = [new TextNode(text)]; }
    get textContent() { return this.children.map(child => child.textContent).join(''); }
    set innerHTML(_) { assert.fail('Unsafe innerHTML sink'); }
    set outerHTML(_) { assert.fail('Unsafe outerHTML sink'); }
    insertAdjacentHTML() { assert.fail('Unsafe insertAdjacentHTML sink'); }
    setAttribute(name, value) { assert(!name.startsWith('on')); this.attributes[name] = value; }
    addEventListener(event, handler) { this.events[event] = handler; }
    focus() { this.focused = true; }
    requestSubmit() { this.submission = this.events.submit({preventDefault() {}}); }
}
function displayText(node) {
    if (node instanceof TextNode) return node.textContent;
    if (node.tagName === 'BR') return '\n';
    if (node.className === 'code-toolbar') return '';
    return node.children.map(displayText).join('');
}
function descendants(node, predicate) {
    if (node instanceof TextNode) return [];
    return (predicate(node) ? [node] : []).concat(node.children.flatMap(child => descendants(child, predicate)));
}
function assertSafeTree(node) {
    if (node instanceof TextNode) return;
    assert(['DIV','BR','PRE','CODE','STRONG','LI','SPAN','BUTTON'].includes(node.tagName), 'Untrusted tag: ' + node.tagName);
    node.children.forEach(assertSafeTree);
}
function expectedBotText(text) { return text.split(/```/).map((part, i) => i % 2 ? part.replace(/^python\r?\n/, '') : part).join(''); }

async function main() {
    const input = JSON.parse(fs.readFileSync(0, 'utf8'));
    const ids = ['ui-state','conversation-list','messages','new-conversation','question-form','question','reset-button',
        'exit-button','send-button','welcome','notice','chat','thinking','conversation-title','conversation-count','no-conversations',
        'ai-status','ai-status-label','ai-status-description','index-status','model-name','preview-banner','sidebar','sidebar-backdrop',
        'menu-button','info-button','info-panel','usage-status','usage-last','usage-day','usage-month','usage-limits','usage-warning','usage-refresh'];
    const elements = Object.fromEntries(ids.map(id => [id, new Element('div')]));
    const conversationId = '<img src=x onerror="globalThis.xss=1">';
    const boot = {conversations:[conversationId], currentConversation:null,
        ai:{state:'unavailable',label:'Niedostępny',description:'Brak klucza API'}, model:'gpt-4o-mini',preview:false};
    if(input.usage && input.scenario !== 'usage') boot.usage = input.usage;
    elements['ui-state'].textContent = JSON.stringify(boot);
    const question = input.question ?? 'Frogger?';
    elements.question.value = question;
    const suggestions = [new Element('button'), new Element('button')];
    suggestions[0].dataset.question = 'Jak poruszać żabą?';
    suggestions[1].dataset.question = 'Jak dodać przeszkody?';
    const requests = [], highlighted = [], copied = [];
    let release;
    const context = {
        document: {
            getElementById: id => elements[id],
            querySelectorAll: selector => selector === '[data-question]' ? suggestions
                : nodes.filter(node => node.dataset.mutation).concat(['new-conversation','reset-button','exit-button','send-button'].map(id => elements[id])),
            createElement: tag => new Element(tag), createTextNode: text => new TextNode(text),
            addEventListener(event, handler) { this[event] = handler; },
        },
        navigator:{clipboard:{writeText:async text => { if(input.clipboardError) throw Error('denied'); copied.push(text); }}},
        confirm: () => input.confirm !== false,
        fetch: async (url, options) => {
            requests.push({url,options});
            if(input.networkError) throw Error('SECRET network details');
            if(input.scenario === 'busy' && url === '/ask') await new Promise(resolve => { release = resolve; });
            let body = input.body;
            if(url === '/api/usage') body = input.usage;
            if(url === '/load_conversation' && input.scenario !== 'history') body = {messages:[]};
            if(url === '/new_conversation') body = {conversation_id:'2',conversations:[conversationId,'2']};
            if(url === '/delete_conversation') body = {status:'deleted',conversations:['2']};
            if(url === '/reset') body = {status:'reset'};
            return {status:input.status ?? 200, ok:input.status === 200 || input.status === undefined,
                json:async () => { if(input.invalidJSON) throw Error('SECRET server HTML'); return body; }};
        },
    };
    context.window = context;
    if(input.highlight !== false) context.hljs = {highlightElement(code) {
        assert.equal(code.tagName,'CODE'); assert(code.children.every(child => child instanceof TextNode)); highlighted.push(code);
    }};
    vm.createContext(context);
    vm.runInContext(fs.readFileSync(path.join(__dirname,'../static/app.js'),'utf8'),context);
    await vm.runInContext('uiReady',context);
    assert.equal(requests.length,0); // Initialization, suggestions and status never send paid requests.
    assert.equal(elements['ai-status-label'].textContent,'Niedostępny');
    assert.equal(elements['index-status'].textContent,''); // Server template supplies the initial unknown status.
    assert(displayText(elements['conversation-list']).includes('Konwersacja ' + conversationId));
    if(input.scenario === 'usage-missing') {
        context.renderUsage(input.usage);
        for(const period of ['day','month']) {
            assert(elements[`usage-${period}`].textContent.includes('brak danych usage'));
            assert(elements[`usage-${period}`].textContent.includes('brak wyceny'));
            assert(!elements[`usage-${period}`].textContent.includes('0 razem'));
            assert(!elements[`usage-${period}`].textContent.includes('0.000000 USD'));
        }
        assert(elements['usage-limits'].textContent.includes('—'));
    } else if(input.scenario === 'usage') {
        context.renderUsage(input.usage);
        assert(elements['usage-last'].textContent.includes('120 razem'));
        assert(elements['usage-day'].textContent.includes('niepełna'));
        assert.equal(elements['usage-warning'].hidden,false);
        assert(elements['usage-limits'].textContent.includes('50'));
        await elements['usage-refresh'].events.click();
        assert.equal(requests[0].url,'/api/usage');
    } else if(input.scenario === 'suggestion') {
        await suggestions[0].events.click();
        assert.equal(elements.question.value,suggestions[0].dataset.question); assert.equal(requests.length,0);
    } else if(input.scenario === 'mobile') {
        elements['menu-button'].events.click(); assert.equal(elements['menu-button'].attributes['aria-expanded'],'true');
        context.document.keydown({key:'Escape'}); assert.equal(elements['menu-button'].attributes['aria-expanded'],'false');
        elements['info-button'].events.click(); assert.equal(elements['info-button'].attributes['aria-expanded'],'true');
    } else if(input.scenario === 'history') {
        await context.loadConversation(conversationId);
        assert.equal(requests[0].url,'/load_conversation');
        const messages = elements.messages.children;
        assert.equal(messages.length,input.body.messages.length*2);
        input.body.messages.forEach((message,index) => {
            assert.equal(displayText(messages[index*2].children[1].children[1]),message.user);
            assert.equal(displayText(messages[index*2+1].children[1].children[1]),expectedBotText(message.bot));
        });
        assert(elements['conversation-list'].children[0].className.includes('active'));
    } else if(input.scenario === 'exit') {
        await elements['exit-button'].events.click();
        assert.equal(requests[0].url,'/exit');
        const body = elements.messages.children[0].children[1].children[1];
        assert.equal(displayText(body),input.body.message+'\nLiczba konwersacji: '+input.body.conversation_count+
            '\nLiczba zadanych pytań: '+input.body.questions_asked+'\nSaldo OpenAI: '+input.body.openai_balance);
        assert.equal(elements['send-button'].disabled,true);
    } else if(input.scenario === 'actions') {
        await context.createNewConversation(); assert.equal(requests[0].url,'/new_conversation');
        await elements['reset-button'].events.click(); assert.equal(requests[1].url,'/reset');
        await context.deleteConversation('2'); assert.equal(requests[2].url,'/delete_conversation');
    } else if(input.scenario === 'cancel') {
        vm.runInContext('currentConversation = conversationList[0]',context);
        await context.deleteConversation(conversationId);
        await elements['reset-button'].events.click();
        await elements['exit-button'].events.click();
        assert.equal(requests.length,0);
    } else if(input.scenario === 'empty') {
        elements.question.value=' \n';
        await elements['question-form'].events.submit({preventDefault(){}});
        assert.equal(requests.length,0);
        assert(elements.notice.textContent.includes('Wpisz pytanie'));
    } else if(input.scenario === 'keyboard') {
        elements.question.events.keydown({key:'Enter',shiftKey:true,preventDefault(){assert.fail('Shift+Enter must keep newline');}});
        elements.question.events.keydown({key:'Enter',isComposing:true,preventDefault(){assert.fail('IME must not send');}});
        assert.equal(requests.length,0);
    } else {
        if(input.scenario !== 'first-send') vm.runInContext('currentConversation = conversationList[0]',context);
        const pending = elements['question-form'].events.submit({preventDefault(){}});
        if(input.scenario === 'busy') {
            await Promise.resolve(); await Promise.resolve();
            assert.equal(elements['send-button'].disabled,true);
            await elements['question-form'].events.submit({preventDefault(){}});
            await context.createNewConversation();
            assert.equal(requests.length,1); release();
        }
        await pending;
        if(boot.usage) {
            assert.equal(requests.pop().url,'/api/usage');
            assert(elements['usage-last'].textContent.includes('120 razem'));
        }
        if(input.scenario === 'first-send') assert.equal(requests.shift().url,'/new_conversation');
        assert.equal(requests.length,1); assert.equal(requests[0].url,'/ask');
        assert.equal(new URLSearchParams(requests[0].options.body).get('question'),question);
        const messages = elements.messages.children;
        assert.equal(messages.length,2);
        assert.equal(displayText(messages[0].children[1].children[1]),question);
        const answer = messages[1].children[1].children[1];
        if(input.networkError || input.invalidJSON) {
            assert(displayText(answer).includes('Nie udało się odebrać odpowiedzi'));
            assert(!displayText(answer).includes('SECRET'));
        } else {
            assert.equal(displayText(answer),expectedBotText(input.body.answer));
            assert.equal(elements['ai-status'].dataset.state,input.status === 200 ? 'available' : 'problem');
        }
        assert.equal(elements['send-button'].disabled,false);
    }
    assertSafeTree(elements.messages); assertSafeTree(elements['conversation-list']);
    const codes = descendants(elements.messages,node => node.tagName === 'CODE');
    assert.equal(highlighted.length,input.highlight === false ? 0 : codes.length);
    if(input.codes) assert.deepEqual(codes.map(code => code.textContent),input.codes);
    const copyButtons = descendants(elements.messages,node => node.className === 'copy-code');
    for(const button of copyButtons) await button.events.click();
    assert.deepEqual(copied,input.clipboardError ? [] : codes.map(code => code.textContent));
    assert.equal(context.xss,undefined);
}
main().catch(error => {console.error(error);process.exitCode=1;});
