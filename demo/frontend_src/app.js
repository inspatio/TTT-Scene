(function() {
    const t = document.createElement("link").relList;
    if (t && t.supports && t.supports("modulepreload")) return;
    for (const r of document.querySelectorAll('link[rel="modulepreload"]')) o(r);
    new MutationObserver(r => {
        for (const s of r)
            if (s.type === "childList")
                for (const i of s.addedNodes) i.tagName === "LINK" && i.rel === "modulepreload" && o(i)
    }).observe(document, {
        childList: !0,
        subtree: !0
    });

    function n(r) {
        const s = {};
        return r.integrity && (s.integrity = r.integrity), r.referrerPolicy && (s.referrerPolicy = r.referrerPolicy), r.crossOrigin === "use-credentials" ? s.credentials = "include" : r.crossOrigin === "anonymous" ? s.credentials = "omit" : s.credentials = "same-origin", s
    }

    function o(r) {
        if (r.ep) return;
        r.ep = !0;
        const s = n(r);
        fetch(r.href, s)
    }
})();
const fi = "modulepreload",
    di = function(e) {
        return "/world/" + e
    },
    cr = {},
    pi = function(t, n, o) {
        let r = Promise.resolve();
        if (n && n.length > 0) {
            let i = function(f) {
                return Promise.all(f.map(u => Promise.resolve(u).then(p => ({
                    status: "fulfilled",
                    value: p
                }), p => ({
                    status: "rejected",
                    reason: p
                }))))
            };
            document.getElementsByTagName("link");
            const l = document.querySelector("meta[property=csp-nonce]"),
                a = (l == null ? void 0 : l.nonce) || (l == null ? void 0 : l.getAttribute("nonce"));
            r = i(n.map(f => {
                if (f = di(f), f in cr) return;
                cr[f] = !0;
                const u = f.endsWith(".css"),
                    p = u ? '[rel="stylesheet"]' : "";
                if (document.querySelector(`link[href="${f}"]${p}`)) return;
                const g = document.createElement("link");
                if (g.rel = u ? "stylesheet" : fi, u || (g.as = "script"), g.crossOrigin = "", g.href = f, a && g.setAttribute("nonce", a), document.head.appendChild(g), u) return new Promise((_, B) => {
                    g.addEventListener("load", _), g.addEventListener("error", () => B(new Error(`Unable to preload CSS for ${f}`)))
                })
            }))
        }

        function s(i) {
            const l = new Event("vite:preloadError", {
                cancelable: !0
            });
            if (l.payload = i, window.dispatchEvent(l), !l.defaultPrevented) throw i
        }
        return r.then(i => {
            for (const l of i || []) l.status === "rejected" && s(l.reason);
            return t().catch(s)
        })
    };
/**
 * @vue/shared v3.5.28
 * (c) 2018-present Yuxi (Evan) You and Vue contributors
 * @license MIT
 **/
function No(e) {
    const t = Object.create(null);
    for (const n of e.split(",")) t[n] = 1;
    return n => n in t
}
const Ce = {},
    Gt = [],
    ht = () => {},
    Xr = () => !1,
    Qn = e => e.charCodeAt(0) === 111 && e.charCodeAt(1) === 110 && (e.charCodeAt(2) > 122 || e.charCodeAt(2) < 97),
    jo = e => e.startsWith("onUpdate:"),
    Ne = Object.assign,
    Uo = (e, t) => {
        const n = e.indexOf(t);
        n > -1 && e.splice(n, 1)
    },
    hi = Object.prototype.hasOwnProperty,
    we = (e, t) => hi.call(e, t),
    oe = Array.isArray,
    Yt = e => Sn(e) === "[object Map]",
    Jr = e => Sn(e) === "[object Set]",
    ur = e => Sn(e) === "[object Date]",
    le = e => typeof e == "function",
    De = e => typeof e == "string",
    gt = e => typeof e == "symbol",
    _e = e => e !== null && typeof e == "object",
    Zr = e => (_e(e) || le(e)) && le(e.then) && le(e.catch),
    Qr = Object.prototype.toString,
    Sn = e => Qr.call(e),
    gi = e => Sn(e).slice(8, -1),
    es = e => Sn(e) === "[object Object]",
    Ho = e => De(e) && e !== "NaN" && e[0] !== "-" && "" + parseInt(e, 10) === e,
    an = No(",key,ref,ref_for,ref_key,onVnodeBeforeMount,onVnodeMounted,onVnodeBeforeUpdate,onVnodeUpdated,onVnodeBeforeUnmount,onVnodeUnmounted"),
    eo = e => {
        const t = Object.create(null);
        return (n => t[n] || (t[n] = e(n)))
    },
    vi = /-\w/g,
    $t = eo(e => e.replace(vi, t => t.slice(1).toUpperCase())),
    mi = /\B([A-Z])/g,
    Wt = eo(e => e.replace(mi, "-$1").toLowerCase()),
    ts = eo(e => e.charAt(0).toUpperCase() + e.slice(1)),
    po = eo(e => e ? `on${ts(e)}` : ""),
    At = (e, t) => !Object.is(e, t),
    ho = (e, ...t) => {
        for (let n = 0; n < e.length; n++) e[n](...t)
    },
    ns = (e, t, n, o = !1) => {
        Object.defineProperty(e, t, {
            configurable: !0,
            enumerable: !1,
            writable: o,
            value: n
        })
    },
    yi = e => {
        const t = parseFloat(e);
        return isNaN(t) ? e : t
    },
    bi = e => {
        const t = De(e) ? Number(e) : NaN;
        return isNaN(t) ? e : t
    };
let fr;
const to = () => fr || (fr = typeof globalThis < "u" ? globalThis : typeof self < "u" ? self : typeof window < "u" ? window : typeof global < "u" ? global : {});

function kt(e) {
    if (oe(e)) {
        const t = {};
        for (let n = 0; n < e.length; n++) {
            const o = e[n],
                r = De(o) ? ki(o) : kt(o);
            if (r)
                for (const s in r) t[s] = r[s]
        }
        return t
    } else if (De(e) || _e(e)) return e
}
const xi = /;(?![^(]*\))/g,
    wi = /:([^]+)/,
    _i = /\/\*[^]*?\*\//g;

function ki(e) {
    const t = {};
    return e.replace(_i, "").split(xi).forEach(n => {
        if (n) {
            const o = n.split(wi);
            o.length > 1 && (t[o[0].trim()] = o[1].trim())
        }
    }), t
}

function de(e) {
    let t = "";
    if (De(e)) t = e;
    else if (oe(e))
        for (let n = 0; n < e.length; n++) {
            const o = de(e[n]);
            o && (t += o + " ")
        } else if (_e(e))
            for (const n in e) e[n] && (t += n + " ");
    return t.trim()
}
const Si = "itemscope,allowfullscreen,formnovalidate,ismap,nomodule,novalidate,readonly",
    Ci = No(Si);

function os(e) {
    return !!e || e === ""
}

function Ti(e, t) {
    if (e.length !== t.length) return !1;
    let n = !0;
    for (let o = 0; n && o < e.length; o++) n = Wo(e[o], t[o]);
    return n
}

function Wo(e, t) {
    if (e === t) return !0;
    let n = ur(e),
        o = ur(t);
    if (n || o) return n && o ? e.getTime() === t.getTime() : !1;
    if (n = gt(e), o = gt(t), n || o) return e === t;
    if (n = oe(e), o = oe(t), n || o) return n && o ? Ti(e, t) : !1;
    if (n = _e(e), o = _e(t), n || o) {
        if (!n || !o) return !1;
        const r = Object.keys(e).length,
            s = Object.keys(t).length;
        if (r !== s) return !1;
        for (const i in e) {
            const l = e.hasOwnProperty(i),
                a = t.hasOwnProperty(i);
            if (l && !a || !l && a || !Wo(e[i], t[i])) return !1
        }
    }
    return String(e) === String(t)
}
const rs = e => !!(e && e.__v_isRef === !0),
    Fe = e => De(e) ? e : e == null ? "" : oe(e) || _e(e) && (e.toString === Qr || !le(e.toString)) ? rs(e) ? Fe(e.value) : JSON.stringify(e, ss, 2) : String(e),
    ss = (e, t) => rs(t) ? ss(e, t.value) : Yt(t) ? {
        [`Map(${t.size})`]: [...t.entries()].reduce((n, [o, r], s) => (n[go(o, s) + " =>"] = r, n), {})
    } : Jr(t) ? {
        [`Set(${t.size})`]: [...t.values()].map(n => go(n))
    } : gt(t) ? go(t) : _e(t) && !oe(t) && !es(t) ? String(t) : t,
    go = (e, t = "") => {
        var n;
        return gt(e) ? `Symbol(${(n=e.description)!=null?n:t})` : e
    };
/**
 * @vue/reactivity v3.5.28
 * (c) 2018-present Yuxi (Evan) You and Vue contributors
 * @license MIT
 **/
let Je;
class Ei {
    constructor(t = !1) {
        this.detached = t, this._active = !0, this._on = 0, this.effects = [], this.cleanups = [], this._isPaused = !1, this.__v_skip = !0, this.parent = Je, !t && Je && (this.index = (Je.scopes || (Je.scopes = [])).push(this) - 1)
    }
    get active() {
        return this._active
    }
    pause() {
        if (this._active) {
            this._isPaused = !0;
            let t, n;
            if (this.scopes)
                for (t = 0, n = this.scopes.length; t < n; t++) this.scopes[t].pause();
            for (t = 0, n = this.effects.length; t < n; t++) this.effects[t].pause()
        }
    }
    resume() {
        if (this._active && this._isPaused) {
            this._isPaused = !1;
            let t, n;
            if (this.scopes)
                for (t = 0, n = this.scopes.length; t < n; t++) this.scopes[t].resume();
            for (t = 0, n = this.effects.length; t < n; t++) this.effects[t].resume()
        }
    }
    run(t) {
        if (this._active) {
            const n = Je;
            try {
                return Je = this, t()
            } finally {
                Je = n
            }
        }
    }
    on() {
        ++this._on === 1 && (this.prevScope = Je, Je = this)
    }
    off() {
        this._on > 0 && --this._on === 0 && (Je = this.prevScope, this.prevScope = void 0)
    }
    stop(t) {
        if (this._active) {
            this._active = !1;
            let n, o;
            for (n = 0, o = this.effects.length; n < o; n++) this.effects[n].stop();
            for (this.effects.length = 0, n = 0, o = this.cleanups.length; n < o; n++) this.cleanups[n]();
            if (this.cleanups.length = 0, this.scopes) {
                for (n = 0, o = this.scopes.length; n < o; n++) this.scopes[n].stop(!0);
                this.scopes.length = 0
            }
            if (!this.detached && this.parent && !t) {
                const r = this.parent.scopes.pop();
                r && r !== this && (this.parent.scopes[this.index] = r, r.index = this.index)
            }
            this.parent = void 0
        }
    }
}

function Mi() {
    return Je
}
let Te;
const vo = new WeakSet;
class is {
    constructor(t) {
        this.fn = t, this.deps = void 0, this.depsTail = void 0, this.flags = 5, this.next = void 0, this.cleanup = void 0, this.scheduler = void 0, Je && Je.active && Je.effects.push(this)
    }
    pause() {
        this.flags |= 64
    }
    resume() {
        this.flags & 64 && (this.flags &= -65, vo.has(this) && (vo.delete(this), this.trigger()))
    }
    notify() {
        this.flags & 2 && !(this.flags & 32) || this.flags & 8 || as(this)
    }
    run() {
        if (!(this.flags & 1)) return this.fn();
        this.flags |= 2, dr(this), cs(this);
        const t = Te,
            n = st;
        Te = this, st = !0;
        try {
            return this.fn()
        } finally {
            us(this), Te = t, st = n, this.flags &= -3
        }
    }
    stop() {
        if (this.flags & 1) {
            for (let t = this.deps; t; t = t.nextDep) qo(t);
            this.deps = this.depsTail = void 0, dr(this), this.onStop && this.onStop(), this.flags &= -2
        }
    }
    trigger() {
        this.flags & 64 ? vo.add(this) : this.scheduler ? this.scheduler() : this.runIfDirty()
    }
    runIfDirty() {
        To(this) && this.run()
    }
    get dirty() {
        return To(this)
    }
}
let ls = 0,
    cn, un;

function as(e, t = !1) {
    if (e.flags |= 8, t) {
        e.next = un, un = e;
        return
    }
    e.next = cn, cn = e
}

function Vo() {
    ls++
}

function Ko() {
    if (--ls > 0) return;
    if (un) {
        let t = un;
        for (un = void 0; t;) {
            const n = t.next;
            t.next = void 0, t.flags &= -9, t = n
        }
    }
    let e;
    for (; cn;) {
        let t = cn;
        for (cn = void 0; t;) {
            const n = t.next;
            if (t.next = void 0, t.flags &= -9, t.flags & 1) try {
                t.trigger()
            } catch (o) {
                e || (e = o)
            }
            t = n
        }
    }
    if (e) throw e
}

function cs(e) {
    for (let t = e.deps; t; t = t.nextDep) t.version = -1, t.prevActiveLink = t.dep.activeLink, t.dep.activeLink = t
}

function us(e) {
    let t, n = e.depsTail,
        o = n;
    for (; o;) {
        const r = o.prevDep;
        o.version === -1 ? (o === n && (n = r), qo(o), Li(o)) : t = o, o.dep.activeLink = o.prevActiveLink, o.prevActiveLink = void 0, o = r
    }
    e.deps = t, e.depsTail = n
}

function To(e) {
    for (let t = e.deps; t; t = t.nextDep)
        if (t.dep.version !== t.version || t.dep.computed && (fs(t.dep.computed) || t.dep.version !== t.version)) return !0;
    return !!e._dirty
}

function fs(e) {
    if (e.flags & 4 && !(e.flags & 16) || (e.flags &= -17, e.globalVersion === gn) || (e.globalVersion = gn, !e.isSSR && e.flags & 128 && (!e.deps && !e._dirty || !To(e)))) return;
    e.flags |= 2;
    const t = e.dep,
        n = Te,
        o = st;
    Te = e, st = !0;
    try {
        cs(e);
        const r = e.fn(e._value);
        (t.version === 0 || At(r, e._value)) && (e.flags |= 128, e._value = r, t.version++)
    } catch (r) {
        throw t.version++, r
    } finally {
        Te = n, st = o, us(e), e.flags &= -3
    }
}

function qo(e, t = !1) {
    const {
        dep: n,
        prevSub: o,
        nextSub: r
    } = e;
    if (o && (o.nextSub = r, e.prevSub = void 0), r && (r.prevSub = o, e.nextSub = void 0), n.subs === e && (n.subs = o, !o && n.computed)) {
        n.computed.flags &= -5;
        for (let s = n.computed.deps; s; s = s.nextDep) qo(s, !0)
    }!t && !--n.sc && n.map && n.map.delete(n.key)
}

function Li(e) {
    const {
        prevDep: t,
        nextDep: n
    } = e;
    t && (t.nextDep = n, e.prevDep = void 0), n && (n.prevDep = t, e.nextDep = void 0)
}
let st = !0;
const ds = [];

function St() {
    ds.push(st), st = !1
}

function Ct() {
    const e = ds.pop();
    st = e === void 0 ? !0 : e
}

function dr(e) {
    const {
        cleanup: t
    } = e;
    if (e.cleanup = void 0, t) {
        const n = Te;
        Te = void 0;
        try {
            t()
        } finally {
            Te = n
        }
    }
}
let gn = 0;
class Pi {
    constructor(t, n) {
        this.sub = t, this.dep = n, this.version = n.version, this.nextDep = this.prevDep = this.nextSub = this.prevSub = this.prevActiveLink = void 0
    }
}
class Go {
    constructor(t) {
        this.computed = t, this.version = 0, this.activeLink = void 0, this.subs = void 0, this.map = void 0, this.key = void 0, this.sc = 0, this.__v_skip = !0
    }
    track(t) {
        if (!Te || !st || Te === this.computed) return;
        let n = this.activeLink;
        if (n === void 0 || n.sub !== Te) n = this.activeLink = new Pi(Te, this), Te.deps ? (n.prevDep = Te.depsTail, Te.depsTail.nextDep = n, Te.depsTail = n) : Te.deps = Te.depsTail = n, ps(n);
        else if (n.version === -1 && (n.version = this.version, n.nextDep)) {
            const o = n.nextDep;
            o.prevDep = n.prevDep, n.prevDep && (n.prevDep.nextDep = o), n.prevDep = Te.depsTail, n.nextDep = void 0, Te.depsTail.nextDep = n, Te.depsTail = n, Te.deps === n && (Te.deps = o)
        }
        return n
    }
    trigger(t) {
        this.version++, gn++, this.notify(t)
    }
    notify(t) {
        Vo();
        try {
            for (let n = this.subs; n; n = n.prevSub) n.sub.notify() && n.sub.dep.notify()
        } finally {
            Ko()
        }
    }
}

function ps(e) {
    if (e.dep.sc++, e.sub.flags & 4) {
        const t = e.dep.computed;
        if (t && !e.dep.subs) {
            t.flags |= 20;
            for (let o = t.deps; o; o = o.nextDep) ps(o)
        }
        const n = e.dep.subs;
        n !== e && (e.prevSub = n, n && (n.nextSub = e)), e.dep.subs = e
    }
}
const Eo = new WeakMap,
    Ut = Symbol(""),
    Mo = Symbol(""),
    vn = Symbol("");

function He(e, t, n) {
    if (st && Te) {
        let o = Eo.get(e);
        o || Eo.set(e, o = new Map);
        let r = o.get(n);
        r || (o.set(n, r = new Go), r.map = o, r.key = n), r.track()
    }
}

function wt(e, t, n, o, r, s) {
    const i = Eo.get(e);
    if (!i) {
        gn++;
        return
    }
    const l = a => {
        a && a.trigger()
    };
    if (Vo(), t === "clear") i.forEach(l);
    else {
        const a = oe(e),
            f = a && Ho(n);
        if (a && n === "length") {
            const u = Number(o);
            i.forEach((p, g) => {
                (g === "length" || g === vn || !gt(g) && g >= u) && l(p)
            })
        } else switch ((n !== void 0 || i.has(void 0)) && l(i.get(n)), f && l(i.get(vn)), t) {
            case "add":
                a ? f && l(i.get("length")) : (l(i.get(Ut)), Yt(e) && l(i.get(Mo)));
                break;
            case "delete":
                a || (l(i.get(Ut)), Yt(e) && l(i.get(Mo)));
                break;
            case "set":
                Yt(e) && l(i.get(Ut));
                break
        }
    }
    Ko()
}

function Vt(e) {
    const t = be(e);
    return t === e ? t : (He(t, "iterate", vn), ot(e) ? t : t.map(it))
}

function no(e) {
    return He(e = be(e), "iterate", vn), e
}

function Pt(e, t) {
    return Tt(e) ? Qt(Ht(e) ? it(t) : t) : it(t)
}
const Ri = {
    __proto__: null,
    [Symbol.iterator]() {
        return mo(this, Symbol.iterator, e => Pt(this, e))
    },
    concat(...e) {
        return Vt(this).concat(...e.map(t => oe(t) ? Vt(t) : t))
    },
    entries() {
        return mo(this, "entries", e => (e[1] = Pt(this, e[1]), e))
    },
    every(e, t) {
        return vt(this, "every", e, t, void 0, arguments)
    },
    filter(e, t) {
        return vt(this, "filter", e, t, n => n.map(o => Pt(this, o)), arguments)
    },
    find(e, t) {
        return vt(this, "find", e, t, n => Pt(this, n), arguments)
    },
    findIndex(e, t) {
        return vt(this, "findIndex", e, t, void 0, arguments)
    },
    findLast(e, t) {
        return vt(this, "findLast", e, t, n => Pt(this, n), arguments)
    },
    findLastIndex(e, t) {
        return vt(this, "findLastIndex", e, t, void 0, arguments)
    },
    forEach(e, t) {
        return vt(this, "forEach", e, t, void 0, arguments)
    },
    includes(...e) {
        return yo(this, "includes", e)
    },
    indexOf(...e) {
        return yo(this, "indexOf", e)
    },
    join(e) {
        return Vt(this).join(e)
    },
    lastIndexOf(...e) {
        return yo(this, "lastIndexOf", e)
    },
    map(e, t) {
        return vt(this, "map", e, t, void 0, arguments)
    },
    pop() {
        return nn(this, "pop")
    },
    push(...e) {
        return nn(this, "push", e)
    },
    reduce(e, ...t) {
        return pr(this, "reduce", e, t)
    },
    reduceRight(e, ...t) {
        return pr(this, "reduceRight", e, t)
    },
    shift() {
        return nn(this, "shift")
    },
    some(e, t) {
        return vt(this, "some", e, t, void 0, arguments)
    },
    splice(...e) {
        return nn(this, "splice", e)
    },
    toReversed() {
        return Vt(this).toReversed()
    },
    toSorted(e) {
        return Vt(this).toSorted(e)
    },
    toSpliced(...e) {
        return Vt(this).toSpliced(...e)
    },
    unshift(...e) {
        return nn(this, "unshift", e)
    },
    values() {
        return mo(this, "values", e => Pt(this, e))
    }
};

function mo(e, t, n) {
    const o = no(e),
        r = o[t]();
    return o !== e && !ot(e) && (r._next = r.next, r.next = () => {
        const s = r._next();
        return s.done || (s.value = n(s.value)), s
    }), r
}
const Ai = Array.prototype;

function vt(e, t, n, o, r, s) {
    const i = no(e),
        l = i !== e && !ot(e),
        a = i[t];
    if (a !== Ai[t]) {
        const p = a.apply(e, s);
        return l ? it(p) : p
    }
    let f = n;
    i !== e && (l ? f = function(p, g) {
        return n.call(this, Pt(e, p), g, e)
    } : n.length > 2 && (f = function(p, g) {
        return n.call(this, p, g, e)
    }));
    const u = a.call(i, f, o);
    return l && r ? r(u) : u
}

function pr(e, t, n, o) {
    const r = no(e);
    let s = n;
    return r !== e && (ot(e) ? n.length > 3 && (s = function(i, l, a) {
        return n.call(this, i, l, a, e)
    }) : s = function(i, l, a) {
        return n.call(this, i, Pt(e, l), a, e)
    }), r[t](s, ...o)
}

function yo(e, t, n) {
    const o = be(e);
    He(o, "iterate", vn);
    const r = o[t](...n);
    return (r === -1 || r === !1) && Jo(n[0]) ? (n[0] = be(n[0]), o[t](...n)) : r
}

function nn(e, t, n = []) {
    St(), Vo();
    const o = be(e)[t].apply(e, n);
    return Ko(), Ct(), o
}
const $i = No("__proto__,__v_isRef,__isVue"),
    hs = new Set(Object.getOwnPropertyNames(Symbol).filter(e => e !== "arguments" && e !== "caller").map(e => Symbol[e]).filter(gt));

function Di(e) {
    gt(e) || (e = String(e));
    const t = be(this);
    return He(t, "has", e), t.hasOwnProperty(e)
}
class gs {
    constructor(t = !1, n = !1) {
        this._isReadonly = t, this._isShallow = n
    }
    get(t, n, o) {
        if (n === "__v_skip") return t.__v_skip;
        const r = this._isReadonly,
            s = this._isShallow;
        if (n === "__v_isReactive") return !r;
        if (n === "__v_isReadonly") return r;
        if (n === "__v_isShallow") return s;
        if (n === "__v_raw") return o === (r ? s ? Wi : bs : s ? ys : ms).get(t) || Object.getPrototypeOf(t) === Object.getPrototypeOf(o) ? t : void 0;
        const i = oe(t);
        if (!r) {
            let a;
            if (i && (a = Ri[n])) return a;
            if (n === "hasOwnProperty") return Di
        }
        const l = Reflect.get(t, n, We(t) ? t : o);
        if ((gt(n) ? hs.has(n) : $i(n)) || (r || He(t, "get", n), s)) return l;
        if (We(l)) {
            const a = i && Ho(n) ? l : l.value;
            return r && _e(a) ? Po(a) : a
        }
        return _e(l) ? r ? Po(l) : bt(l) : l
    }
}
class vs extends gs {
    constructor(t = !1) {
        super(!1, t)
    }
    set(t, n, o, r) {
        let s = t[n];
        const i = oe(t) && Ho(n);
        if (!this._isShallow) {
            const f = Tt(s);
            if (!ot(o) && !Tt(o) && (s = be(s), o = be(o)), !i && We(s) && !We(o)) return f || (s.value = o), !0
        }
        const l = i ? Number(n) < t.length : we(t, n),
            a = Reflect.set(t, n, o, We(t) ? t : r);
        return t === be(r) && (l ? At(o, s) && wt(t, "set", n, o) : wt(t, "add", n, o)), a
    }
    deleteProperty(t, n) {
        const o = we(t, n);
        t[n];
        const r = Reflect.deleteProperty(t, n);
        return r && o && wt(t, "delete", n, void 0), r
    }
    has(t, n) {
        const o = Reflect.has(t, n);
        return (!gt(n) || !hs.has(n)) && He(t, "has", n), o
    }
    ownKeys(t) {
        return He(t, "iterate", oe(t) ? "length" : Ut), Reflect.ownKeys(t)
    }
}
class Oi extends gs {
    constructor(t = !1) {
        super(!0, t)
    }
    set(t, n) {
        return !0
    }
    deleteProperty(t, n) {
        return !0
    }
}
const zi = new vs,
    Fi = new Oi,
    Ii = new vs(!0);
const Lo = e => e,
    Dn = e => Reflect.getPrototypeOf(e);

function Bi(e, t, n) {
    return function(...o) {
        const r = this.__v_raw,
            s = be(r),
            i = Yt(s),
            l = e === "entries" || e === Symbol.iterator && i,
            a = e === "keys" && i,
            f = r[e](...o),
            u = n ? Lo : t ? Qt : it;
        return !t && He(s, "iterate", a ? Mo : Ut), Ne(Object.create(f), {
            next() {
                const {
                    value: p,
                    done: g
                } = f.next();
                return g ? {
                    value: p,
                    done: g
                } : {
                    value: l ? [u(p[0]), u(p[1])] : u(p),
                    done: g
                }
            }
        })
    }
}

function On(e) {
    return function(...t) {
        return e === "delete" ? !1 : e === "clear" ? void 0 : this
    }
}

function Ni(e, t) {
    const n = {
        get(r) {
            const s = this.__v_raw,
                i = be(s),
                l = be(r);
            e || (At(r, l) && He(i, "get", r), He(i, "get", l));
            const {
                has: a
            } = Dn(i), f = t ? Lo : e ? Qt : it;
            if (a.call(i, r)) return f(s.get(r));
            if (a.call(i, l)) return f(s.get(l));
            s !== i && s.get(r)
        },
        get size() {
            const r = this.__v_raw;
            return !e && He(be(r), "iterate", Ut), r.size
        },
        has(r) {
            const s = this.__v_raw,
                i = be(s),
                l = be(r);
            return e || (At(r, l) && He(i, "has", r), He(i, "has", l)), r === l ? s.has(r) : s.has(r) || s.has(l)
        },
        forEach(r, s) {
            const i = this,
                l = i.__v_raw,
                a = be(l),
                f = t ? Lo : e ? Qt : it;
            return !e && He(a, "iterate", Ut), l.forEach((u, p) => r.call(s, f(u), f(p), i))
        }
    };
    return Ne(n, e ? {
        add: On("add"),
        set: On("set"),
        delete: On("delete"),
        clear: On("clear")
    } : {
        add(r) {
            !t && !ot(r) && !Tt(r) && (r = be(r));
            const s = be(this);
            return Dn(s).has.call(s, r) || (s.add(r), wt(s, "add", r, r)), this
        },
        set(r, s) {
            !t && !ot(s) && !Tt(s) && (s = be(s));
            const i = be(this),
                {
                    has: l,
                    get: a
                } = Dn(i);
            let f = l.call(i, r);
            f || (r = be(r), f = l.call(i, r));
            const u = a.call(i, r);
            return i.set(r, s), f ? At(s, u) && wt(i, "set", r, s) : wt(i, "add", r, s), this
        },
        delete(r) {
            const s = be(this),
                {
                    has: i,
                    get: l
                } = Dn(s);
            let a = i.call(s, r);
            a || (r = be(r), a = i.call(s, r)), l && l.call(s, r);
            const f = s.delete(r);
            return a && wt(s, "delete", r, void 0), f
        },
        clear() {
            const r = be(this),
                s = r.size !== 0,
                i = r.clear();
            return s && wt(r, "clear", void 0, void 0), i
        }
    }), ["keys", "values", "entries", Symbol.iterator].forEach(r => {
        n[r] = Bi(r, e, t)
    }), n
}

function Yo(e, t) {
    const n = Ni(e, t);
    return (o, r, s) => r === "__v_isReactive" ? !e : r === "__v_isReadonly" ? e : r === "__v_raw" ? o : Reflect.get(we(n, r) && r in o ? n : o, r, s)
}
const ji = {
        get: Yo(!1, !1)
    },
    Ui = {
        get: Yo(!1, !0)
    },
    Hi = {
        get: Yo(!0, !1)
    };
const ms = new WeakMap,
    ys = new WeakMap,
    bs = new WeakMap,
    Wi = new WeakMap;

function Vi(e) {
    switch (e) {
        case "Object":
        case "Array":
            return 1;
        case "Map":
        case "Set":
        case "WeakMap":
        case "WeakSet":
            return 2;
        default:
            return 0
    }
}

function Ki(e) {
    return e.__v_skip || !Object.isExtensible(e) ? 0 : Vi(gi(e))
}

function bt(e) {
    return Tt(e) ? e : Xo(e, !1, zi, ji, ms)
}

function qi(e) {
    return Xo(e, !1, Ii, Ui, ys)
}

function Po(e) {
    return Xo(e, !0, Fi, Hi, bs)
}

function Xo(e, t, n, o, r) {
    if (!_e(e) || e.__v_raw && !(t && e.__v_isReactive)) return e;
    const s = Ki(e);
    if (s === 0) return e;
    const i = r.get(e);
    if (i) return i;
    const l = new Proxy(e, s === 2 ? o : n);
    return r.set(e, l), l
}

function Ht(e) {
    return Tt(e) ? Ht(e.__v_raw) : !!(e && e.__v_isReactive)
}

function Tt(e) {
    return !!(e && e.__v_isReadonly)
}

function ot(e) {
    return !!(e && e.__v_isShallow)
}

function Jo(e) {
    return e ? !!e.__v_raw : !1
}

function be(e) {
    const t = e && e.__v_raw;
    return t ? be(t) : e
}

function Gi(e) {
    return !we(e, "__v_skip") && Object.isExtensible(e) && ns(e, "__v_skip", !0), e
}
const it = e => _e(e) ? bt(e) : e,
    Qt = e => _e(e) ? Po(e) : e;

function We(e) {
    return e ? e.__v_isRef === !0 : !1
}

function V(e) {
    return Yi(e, !1)
}

function Yi(e, t) {
    return We(e) ? e : new Xi(e, t)
}
class Xi {
    constructor(t, n) {
        this.dep = new Go, this.__v_isRef = !0, this.__v_isShallow = !1, this._rawValue = n ? t : be(t), this._value = n ? t : it(t), this.__v_isShallow = n
    }
    get value() {
        return this.dep.track(), this._value
    }
    set value(t) {
        const n = this._rawValue,
            o = this.__v_isShallow || ot(t) || Tt(t);
        t = o ? t : be(t), At(t, n) && (this._rawValue = t, this._value = o ? t : it(t), this.dep.trigger())
    }
}

function ce(e) {
    return We(e) ? e.value : e
}
const Ji = {
    get: (e, t, n) => t === "__v_raw" ? e : ce(Reflect.get(e, t, n)),
    set: (e, t, n, o) => {
        const r = e[t];
        return We(r) && !We(n) ? (r.value = n, !0) : Reflect.set(e, t, n, o)
    }
};

function xs(e) {
    return Ht(e) ? e : new Proxy(e, Ji)
}
class Zi {
    constructor(t, n, o) {
        this.fn = t, this.setter = n, this._value = void 0, this.dep = new Go(this), this.__v_isRef = !0, this.deps = void 0, this.depsTail = void 0, this.flags = 16, this.globalVersion = gn - 1, this.next = void 0, this.effect = this, this.__v_isReadonly = !n, this.isSSR = o
    }
    notify() {
        if (this.flags |= 16, !(this.flags & 8) && Te !== this) return as(this, !0), !0
    }
    get value() {
        const t = this.dep.track();
        return fs(this), t && (t.version = this.dep.version), this._value
    }
    set value(t) {
        this.setter && this.setter(t)
    }
}

function Qi(e, t, n = !1) {
    let o, r;
    return le(e) ? o = e : (o = e.get, r = e.set), new Zi(o, r, n)
}
const zn = {},
    Wn = new WeakMap;
let Nt;

function el(e, t = !1, n = Nt) {
    if (n) {
        let o = Wn.get(n);
        o || Wn.set(n, o = []), o.push(e)
    }
}

function tl(e, t, n = Ce) {
    const {
        immediate: o,
        deep: r,
        once: s,
        scheduler: i,
        augmentJob: l,
        call: a
    } = n, f = m => r ? m : ot(m) || r === !1 || r === 0 ? _t(m, 1) : _t(m);
    let u, p, g, _, B = !1,
        M = !1;
    if (We(e) ? (p = () => e.value, B = ot(e)) : Ht(e) ? (p = () => f(e), B = !0) : oe(e) ? (M = !0, B = e.some(m => Ht(m) || ot(m)), p = () => e.map(m => {
            if (We(m)) return m.value;
            if (Ht(m)) return f(m);
            if (le(m)) return a ? a(m, 2) : m()
        })) : le(e) ? t ? p = a ? () => a(e, 2) : e : p = () => {
            if (g) {
                St();
                try {
                    g()
                } finally {
                    Ct()
                }
            }
            const m = Nt;
            Nt = u;
            try {
                return a ? a(e, 3, [_]) : e(_)
            } finally {
                Nt = m
            }
        } : p = ht, t && r) {
        const m = p,
            P = r === !0 ? 1 / 0 : r;
        p = () => _t(m(), P)
    }
    const q = Mi(),
        G = () => {
            u.stop(), q && q.active && Uo(q.effects, u)
        };
    if (s && t) {
        const m = t;
        t = (...P) => {
            m(...P), G()
        }
    }
    let I = M ? new Array(e.length).fill(zn) : zn;
    const R = m => {
        if (!(!(u.flags & 1) || !u.dirty && !m))
            if (t) {
                const P = u.run();
                if (r || B || (M ? P.some((W, A) => At(W, I[A])) : At(P, I))) {
                    g && g();
                    const W = Nt;
                    Nt = u;
                    try {
                        const A = [P, I === zn ? void 0 : M && I[0] === zn ? [] : I, _];
                        I = P, a ? a(t, 3, A) : t(...A)
                    } finally {
                        Nt = W
                    }
                }
            } else u.run()
    };
    return l && l(R), u = new is(p), u.scheduler = i ? () => i(R, !1) : R, _ = m => el(m, !1, u), g = u.onStop = () => {
        const m = Wn.get(u);
        if (m) {
            if (a) a(m, 4);
            else
                for (const P of m) P();
            Wn.delete(u)
        }
    }, t ? o ? R(!0) : I = u.run() : i ? i(R.bind(null, !0), !0) : u.run(), G.pause = u.pause.bind(u), G.resume = u.resume.bind(u), G.stop = G, G
}

function _t(e, t = 1 / 0, n) {
    if (t <= 0 || !_e(e) || e.__v_skip || (n = n || new Map, (n.get(e) || 0) >= t)) return e;
    if (n.set(e, t), t--, We(e)) _t(e.value, t, n);
    else if (oe(e))
        for (let o = 0; o < e.length; o++) _t(e[o], t, n);
    else if (Jr(e) || Yt(e)) e.forEach(o => {
        _t(o, t, n)
    });
    else if (es(e)) {
        for (const o in e) _t(e[o], t, n);
        for (const o of Object.getOwnPropertySymbols(e)) Object.prototype.propertyIsEnumerable.call(e, o) && _t(e[o], t, n)
    }
    return e
}
/**
 * @vue/runtime-core v3.5.28
 * (c) 2018-present Yuxi (Evan) You and Vue contributors
 * @license MIT
 **/
function Cn(e, t, n, o) {
    try {
        return o ? e(...o) : e()
    } catch (r) {
        oo(r, t, n)
    }
}

function lt(e, t, n, o) {
    if (le(e)) {
        const r = Cn(e, t, n, o);
        return r && Zr(r) && r.catch(s => {
            oo(s, t, n)
        }), r
    }
    if (oe(e)) {
        const r = [];
        for (let s = 0; s < e.length; s++) r.push(lt(e[s], t, n, o));
        return r
    }
}

function oo(e, t, n, o = !0) {
    const r = t ? t.vnode : null,
        {
            errorHandler: s,
            throwUnhandledErrorInProduction: i
        } = t && t.appContext.config || Ce;
    if (t) {
        let l = t.parent;
        const a = t.proxy,
            f = `https://vuejs.org/error-reference/#runtime-${n}`;
        for (; l;) {
            const u = l.ec;
            if (u) {
                for (let p = 0; p < u.length; p++)
                    if (u[p](e, a, f) === !1) return
            }
            l = l.parent
        }
        if (s) {
            St(), Cn(s, null, 10, [e, a, f]), Ct();
            return
        }
    }
    nl(e, n, r, o, i)
}

function nl(e, t, n, o = !0, r = !1) {
    if (r) throw e;
    console.error(e)
}
const qe = [];
let ft = -1;
const Xt = [];
let Rt = null,
    Kt = 0;
const ws = Promise.resolve();
let Vn = null;

function qt(e) {
    const t = Vn || ws;
    return e ? t.then(this ? e.bind(this) : e) : t
}

function ol(e) {
    let t = ft + 1,
        n = qe.length;
    for (; t < n;) {
        const o = t + n >>> 1,
            r = qe[o],
            s = mn(r);
        s < e || s === e && r.flags & 2 ? t = o + 1 : n = o
    }
    return t
}

function Zo(e) {
    if (!(e.flags & 1)) {
        const t = mn(e),
            n = qe[qe.length - 1];
        !n || !(e.flags & 2) && t >= mn(n) ? qe.push(e) : qe.splice(ol(t), 0, e), e.flags |= 1, _s()
    }
}

function _s() {
    Vn || (Vn = ws.then(Ss))
}

function rl(e) {
    oe(e) ? Xt.push(...e) : Rt && e.id === -1 ? Rt.splice(Kt + 1, 0, e) : e.flags & 1 || (Xt.push(e), e.flags |= 1), _s()
}

function hr(e, t, n = ft + 1) {
    for (; n < qe.length; n++) {
        const o = qe[n];
        if (o && o.flags & 2) {
            if (e && o.id !== e.uid) continue;
            qe.splice(n, 1), n--, o.flags & 4 && (o.flags &= -2), o(), o.flags & 4 || (o.flags &= -2)
        }
    }
}

function ks(e) {
    if (Xt.length) {
        const t = [...new Set(Xt)].sort((n, o) => mn(n) - mn(o));
        if (Xt.length = 0, Rt) {
            Rt.push(...t);
            return
        }
        for (Rt = t, Kt = 0; Kt < Rt.length; Kt++) {
            const n = Rt[Kt];
            n.flags & 4 && (n.flags &= -2), n.flags & 8 || n(), n.flags &= -2
        }
        Rt = null, Kt = 0
    }
}
const mn = e => e.id == null ? e.flags & 2 ? -1 : 1 / 0 : e.id;

function Ss(e) {
    try {
        for (ft = 0; ft < qe.length; ft++) {
            const t = qe[ft];
            t && !(t.flags & 8) && (t.flags & 4 && (t.flags &= -2), Cn(t, t.i, t.i ? 15 : 14), t.flags & 4 || (t.flags &= -2))
        }
    } finally {
        for (; ft < qe.length; ft++) {
            const t = qe[ft];
            t && (t.flags &= -2)
        }
        ft = -1, qe.length = 0, ks(), Vn = null, (qe.length || Xt.length) && Ss()
    }
}
let nt = null,
    Cs = null;

function Kn(e) {
    const t = nt;
    return nt = e, Cs = e && e.type.__scopeId || null, t
}

function Ro(e, t = nt, n) {
    if (!t || e._n) return e;
    const o = (...r) => {
        o._d && Yn(-1);
        const s = Kn(t);
        let i;
        try {
            i = e(...r)
        } finally {
            Kn(s), o._d && Yn(1)
        }
        return i
    };
    return o._n = !0, o._c = !0, o._d = !0, o
}

function yn(e, t) {
    if (nt === null) return e;
    const n = ao(nt),
        o = e.dirs || (e.dirs = []);
    for (let r = 0; r < t.length; r++) {
        let [s, i, l, a = Ce] = t[r];
        s && (le(s) && (s = {
            mounted: s,
            updated: s
        }), s.deep && _t(i), o.push({
            dir: s,
            instance: n,
            value: i,
            oldValue: void 0,
            arg: l,
            modifiers: a
        }))
    }
    return e
}

function zt(e, t, n, o) {
    const r = e.dirs,
        s = t && t.dirs;
    for (let i = 0; i < r.length; i++) {
        const l = r[i];
        s && (l.oldValue = s[i].value);
        let a = l.dir[o];
        a && (St(), lt(a, n, 8, [e.el, l, e, t]), Ct())
    }
}

function sl(e, t) {
    if (Ye) {
        let n = Ye.provides;
        const o = Ye.parent && Ye.parent.provides;
        o === n && (n = Ye.provides = Object.create(o)), n[e] = t
    }
}

function Nn(e, t, n = !1) {
    const o = ri();
    if (o || Jt) {
        let r = Jt ? Jt._context.provides : o ? o.parent == null || o.ce ? o.vnode.appContext && o.vnode.appContext.provides : o.parent.provides : void 0;
        if (r && e in r) return r[e];
        if (arguments.length > 1) return n && le(t) ? t.call(o && o.proxy) : t
    }
}
const il = Symbol.for("v-scx"),
    ll = () => Nn(il);

function rt(e, t, n) {
    return Ts(e, t, n)
}

function Ts(e, t, n = Ce) {
    const {
        immediate: o,
        deep: r,
        flush: s,
        once: i
    } = n, l = Ne({}, n), a = t && o || !t && s !== "post";
    let f;
    if (wn) {
        if (s === "sync") {
            const _ = ll();
            f = _.__watcherHandles || (_.__watcherHandles = [])
        } else if (!a) {
            const _ = () => {};
            return _.stop = ht, _.resume = ht, _.pause = ht, _
        }
    }
    const u = Ye;
    l.call = (_, B, M) => lt(_, u, B, M);
    let p = !1;
    s === "post" ? l.scheduler = _ => {
        Xe(_, u && u.suspense)
    } : s !== "sync" && (p = !0, l.scheduler = (_, B) => {
        B ? _() : Zo(_)
    }), l.augmentJob = _ => {
        t && (_.flags |= 4), p && (_.flags |= 2, u && (_.id = u.uid, _.i = u))
    };
    const g = tl(e, t, l);
    return wn && (f ? f.push(g) : a && g()), g
}

function al(e, t, n) {
    const o = this.proxy,
        r = De(e) ? e.includes(".") ? Es(o, e) : () => o[e] : e.bind(o, o);
    let s;
    le(t) ? s = t : (s = t.handler, n = t);
    const i = Tn(this),
        l = Ts(r, s.bind(o), n);
    return i(), l
}

function Es(e, t) {
    const n = t.split(".");
    return () => {
        let o = e;
        for (let r = 0; r < n.length && o; r++) o = o[n[r]];
        return o
    }
}
const cl = Symbol("_vte"),
    Ms = e => e.__isTeleport,
    dt = Symbol("_leaveCb"),
    on = Symbol("_enterCb");

function ul() {
    const e = {
        isMounted: !1,
        isLeaving: !1,
        isUnmounting: !1,
        leavingVNodes: new Map
    };
    return at(() => {
        e.isMounted = !0
    }), zs(() => {
        e.isUnmounting = !0
    }), e
}
const tt = [Function, Array],
    Ls = {
        mode: String,
        appear: Boolean,
        persisted: Boolean,
        onBeforeEnter: tt,
        onEnter: tt,
        onAfterEnter: tt,
        onEnterCancelled: tt,
        onBeforeLeave: tt,
        onLeave: tt,
        onAfterLeave: tt,
        onLeaveCancelled: tt,
        onBeforeAppear: tt,
        onAppear: tt,
        onAfterAppear: tt,
        onAppearCancelled: tt
    },
    Ps = e => {
        const t = e.subTree;
        return t.component ? Ps(t.component) : t
    },
    fl = {
        name: "BaseTransition",
        props: Ls,
        setup(e, {
            slots: t
        }) {
            const n = ri(),
                o = ul();
            return () => {
                const r = t.default && $s(t.default(), !0);
                if (!r || !r.length) return;
                const s = Rs(r),
                    i = be(e),
                    {
                        mode: l
                    } = i;
                if (o.isLeaving) return bo(s);
                const a = gr(s);
                if (!a) return bo(s);
                let f = Ao(a, i, o, n, p => f = p);
                a.type !== Ge && bn(a, f);
                let u = n.subTree && gr(n.subTree);
                if (u && u.type !== Ge && !jt(u, a) && Ps(n).type !== Ge) {
                    let p = Ao(u, i, o, n);
                    if (bn(u, p), l === "out-in" && a.type !== Ge) return o.isLeaving = !0, p.afterLeave = () => {
                        o.isLeaving = !1, n.job.flags & 8 || n.update(), delete p.afterLeave, u = void 0
                    }, bo(s);
                    l === "in-out" && a.type !== Ge ? p.delayLeave = (g, _, B) => {
                        const M = As(o, u);
                        M[String(u.key)] = u, g[dt] = () => {
                            _(), g[dt] = void 0, delete f.delayedLeave, u = void 0
                        }, f.delayedLeave = () => {
                            B(), delete f.delayedLeave, u = void 0
                        }
                    } : u = void 0
                } else u && (u = void 0);
                return s
            }
        }
    };

function Rs(e) {
    let t = e[0];
    if (e.length > 1) {
        for (const n of e)
            if (n.type !== Ge) {
                t = n;
                break
            }
    }
    return t
}
const dl = fl;

function As(e, t) {
    const {
        leavingVNodes: n
    } = e;
    let o = n.get(t.type);
    return o || (o = Object.create(null), n.set(t.type, o)), o
}

function Ao(e, t, n, o, r) {
    const {
        appear: s,
        mode: i,
        persisted: l = !1,
        onBeforeEnter: a,
        onEnter: f,
        onAfterEnter: u,
        onEnterCancelled: p,
        onBeforeLeave: g,
        onLeave: _,
        onAfterLeave: B,
        onLeaveCancelled: M,
        onBeforeAppear: q,
        onAppear: G,
        onAfterAppear: I,
        onAppearCancelled: R
    } = t, m = String(e.key), P = As(n, e), W = (C, Y) => {
        C && lt(C, o, 9, Y)
    }, A = (C, Y) => {
        const re = Y[1];
        W(C, Y), oe(C) ? C.every(z => z.length <= 1) && re() : C.length <= 1 && re()
    }, j = {
        mode: i,
        persisted: l,
        beforeEnter(C) {
            let Y = a;
            if (!n.isMounted)
                if (s) Y = q || a;
                else return;
            C[dt] && C[dt](!0);
            const re = P[m];
            re && jt(e, re) && re.el[dt] && re.el[dt](), W(Y, [C])
        },
        enter(C) {
            let Y = f,
                re = u,
                z = p;
            if (!n.isMounted)
                if (s) Y = G || f, re = I || u, z = R || p;
                else return;
            let $ = !1;
            C[on] = ve => {
                $ || ($ = !0, ve ? W(z, [C]) : W(re, [C]), j.delayedLeave && j.delayedLeave(), C[on] = void 0)
            };
            const Z = C[on].bind(null, !1);
            Y ? A(Y, [C, Z]) : Z()
        },
        leave(C, Y) {
            const re = String(e.key);
            if (C[on] && C[on](!0), n.isUnmounting) return Y();
            W(g, [C]);
            let z = !1;
            C[dt] = Z => {
                z || (z = !0, Y(), Z ? W(M, [C]) : W(B, [C]), C[dt] = void 0, P[re] === e && delete P[re])
            };
            const $ = C[dt].bind(null, !1);
            P[re] = e, _ ? A(_, [C, $]) : $()
        },
        clone(C) {
            const Y = Ao(C, t, n, o, r);
            return r && r(Y), Y
        }
    };
    return j
}

function bo(e) {
    if (ro(e)) return e = Dt(e), e.children = null, e
}

function gr(e) {
    if (!ro(e)) return Ms(e.type) && e.children ? Rs(e.children) : e;
    if (e.component) return e.component.subTree;
    const {
        shapeFlag: t,
        children: n
    } = e;
    if (n) {
        if (t & 16) return n[0];
        if (t & 32 && le(n.default)) return n.default()
    }
}

function bn(e, t) {
    e.shapeFlag & 6 && e.component ? (e.transition = t, bn(e.component.subTree, t)) : e.shapeFlag & 128 ? (e.ssContent.transition = t.clone(e.ssContent), e.ssFallback.transition = t.clone(e.ssFallback)) : e.transition = t
}

function $s(e, t = !1, n) {
    let o = [],
        r = 0;
    for (let s = 0; s < e.length; s++) {
        let i = e[s];
        const l = n == null ? i.key : String(n) + String(i.key != null ? i.key : s);
        i.type === Qe ? (i.patchFlag & 128 && r++, o = o.concat($s(i.children, t, l))) : (t || i.type !== Ge) && o.push(l != null ? Dt(i, {
            key: l
        }) : i)
    }
    if (r > 1)
        for (let s = 0; s < o.length; s++) o[s].patchFlag = -2;
    return o
}

function Ds(e) {
    e.ids = [e.ids[0] + e.ids[2]++ + "-", 0, 0]
}

function vr(e, t) {
    let n;
    return !!((n = Object.getOwnPropertyDescriptor(e, t)) && !n.configurable)
}
const qn = new WeakMap;

function fn(e, t, n, o, r = !1) {
    if (oe(e)) {
        e.forEach((M, q) => fn(M, t && (oe(t) ? t[q] : t), n, o, r));
        return
    }
    if (dn(o) && !r) {
        o.shapeFlag & 512 && o.type.__asyncResolved && o.component.subTree.component && fn(e, t, n, o.component.subTree);
        return
    }
    const s = o.shapeFlag & 4 ? ao(o.component) : o.el,
        i = r ? null : s,
        {
            i: l,
            r: a
        } = e,
        f = t && t.r,
        u = l.refs === Ce ? l.refs = {} : l.refs,
        p = l.setupState,
        g = be(p),
        _ = p === Ce ? Xr : M => vr(u, M) ? !1 : we(g, M),
        B = (M, q) => !(q && vr(u, q));
    if (f != null && f !== a) {
        if (mr(t), De(f)) u[f] = null, _(f) && (p[f] = null);
        else if (We(f)) {
            const M = t;
            B(f, M.k) && (f.value = null), M.k && (u[M.k] = null)
        }
    }
    if (le(a)) Cn(a, l, 12, [i, u]);
    else {
        const M = De(a),
            q = We(a);
        if (M || q) {
            const G = () => {
                if (e.f) {
                    const I = M ? _(a) ? p[a] : u[a] : B() || !e.k ? a.value : u[e.k];
                    if (r) oe(I) && Uo(I, s);
                    else if (oe(I)) I.includes(s) || I.push(s);
                    else if (M) u[a] = [s], _(a) && (p[a] = u[a]);
                    else {
                        const R = [s];
                        B(a, e.k) && (a.value = R), e.k && (u[e.k] = R)
                    }
                } else M ? (u[a] = i, _(a) && (p[a] = i)) : q && (B(a, e.k) && (a.value = i), e.k && (u[e.k] = i))
            };
            if (i) {
                const I = () => {
                    G(), qn.delete(e)
                };
                I.id = -1, qn.set(e, I), Xe(I, n)
            } else mr(e), G()
        }
    }
}

function mr(e) {
    const t = qn.get(e);
    t && (t.flags |= 8, qn.delete(e))
}
to().requestIdleCallback;
to().cancelIdleCallback;
const dn = e => !!e.type.__asyncLoader,
    ro = e => e.type.__isKeepAlive;

function pl(e, t) {
    Os(e, "a", t)
}

function hl(e, t) {
    Os(e, "da", t)
}

function Os(e, t, n = Ye) {
    const o = e.__wdc || (e.__wdc = () => {
        let r = n;
        for (; r;) {
            if (r.isDeactivated) return;
            r = r.parent
        }
        return e()
    });
    if (so(t, o, n), n) {
        let r = n.parent;
        for (; r && r.parent;) ro(r.parent.vnode) && gl(o, t, n, r), r = r.parent
    }
}

function gl(e, t, n, o) {
    const r = so(t, e, o, !0);
    ct(() => {
        Uo(o[t], r)
    }, n)
}

function so(e, t, n = Ye, o = !1) {
    if (n) {
        const r = n[e] || (n[e] = []),
            s = t.__weh || (t.__weh = (...i) => {
                St();
                const l = Tn(n),
                    a = lt(t, n, e, i);
                return l(), Ct(), a
            });
        return o ? r.unshift(s) : r.push(s), s
    }
}
const Et = e => (t, n = Ye) => {
        (!wn || e === "sp") && so(e, (...o) => t(...o), n)
    },
    vl = Et("bm"),
    at = Et("m"),
    ml = Et("bu"),
    yl = Et("u"),
    zs = Et("bum"),
    ct = Et("um"),
    bl = Et("sp"),
    xl = Et("rtg"),
    wl = Et("rtc");

function _l(e, t = Ye) {
    so("ec", e, t)
}
const kl = Symbol.for("v-ndc");

function Fs(e, t, n, o) {
    let r;
    const s = n,
        i = oe(e);
    if (i || De(e)) {
        const l = i && Ht(e);
        let a = !1,
            f = !1;
        l && (a = !ot(e), f = Tt(e), e = no(e)), r = new Array(e.length);
        for (let u = 0, p = e.length; u < p; u++) r[u] = t(a ? f ? Qt(it(e[u])) : it(e[u]) : e[u], u, void 0, s)
    } else if (typeof e == "number") {
        r = new Array(e);
        for (let l = 0; l < e; l++) r[l] = t(l + 1, l, void 0, s)
    } else if (_e(e))
        if (e[Symbol.iterator]) r = Array.from(e, (l, a) => t(l, a, void 0, s));
        else {
            const l = Object.keys(e);
            r = new Array(l.length);
            for (let a = 0, f = l.length; a < f; a++) {
                const u = l[a];
                r[a] = t(e[u], u, a, s)
            }
        }
    else r = [];
    return r
}
const $o = e => e ? si(e) ? ao(e) : $o(e.parent) : null,
    pn = Ne(Object.create(null), {
        $: e => e,
        $el: e => e.vnode.el,
        $data: e => e.data,
        $props: e => e.props,
        $attrs: e => e.attrs,
        $slots: e => e.slots,
        $refs: e => e.refs,
        $parent: e => $o(e.parent),
        $root: e => $o(e.root),
        $host: e => e.ce,
        $emit: e => e.emit,
        $options: e => Bs(e),
        $forceUpdate: e => e.f || (e.f = () => {
            Zo(e.update)
        }),
        $nextTick: e => e.n || (e.n = qt.bind(e.proxy)),
        $watch: e => al.bind(e)
    }),
    xo = (e, t) => e !== Ce && !e.__isScriptSetup && we(e, t),
    Sl = {
        get({
            _: e
        }, t) {
            if (t === "__v_skip") return !0;
            const {
                ctx: n,
                setupState: o,
                data: r,
                props: s,
                accessCache: i,
                type: l,
                appContext: a
            } = e;
            if (t[0] !== "$") {
                const g = i[t];
                if (g !== void 0) switch (g) {
                    case 1:
                        return o[t];
                    case 2:
                        return r[t];
                    case 4:
                        return n[t];
                    case 3:
                        return s[t]
                } else {
                    if (xo(o, t)) return i[t] = 1, o[t];
                    if (r !== Ce && we(r, t)) return i[t] = 2, r[t];
                    if (we(s, t)) return i[t] = 3, s[t];
                    if (n !== Ce && we(n, t)) return i[t] = 4, n[t];
                    Do && (i[t] = 0)
                }
            }
            const f = pn[t];
            let u, p;
            if (f) return t === "$attrs" && He(e.attrs, "get", ""), f(e);
            if ((u = l.__cssModules) && (u = u[t])) return u;
            if (n !== Ce && we(n, t)) return i[t] = 4, n[t];
            if (p = a.config.globalProperties, we(p, t)) return p[t]
        },
        set({
            _: e
        }, t, n) {
            const {
                data: o,
                setupState: r,
                ctx: s
            } = e;
            return xo(r, t) ? (r[t] = n, !0) : o !== Ce && we(o, t) ? (o[t] = n, !0) : we(e.props, t) || t[0] === "$" && t.slice(1) in e ? !1 : (s[t] = n, !0)
        },
        has({
            _: {
                data: e,
                setupState: t,
                accessCache: n,
                ctx: o,
                appContext: r,
                props: s,
                type: i
            }
        }, l) {
            let a;
            return !!(n[l] || e !== Ce && l[0] !== "$" && we(e, l) || xo(t, l) || we(s, l) || we(o, l) || we(pn, l) || we(r.config.globalProperties, l) || (a = i.__cssModules) && a[l])
        },
        defineProperty(e, t, n) {
            return n.get != null ? e._.accessCache[t] = 0 : we(n, "value") && this.set(e, t, n.value, null), Reflect.defineProperty(e, t, n)
        }
    };

function yr(e) {
    return oe(e) ? e.reduce((t, n) => (t[n] = null, t), {}) : e
}
let Do = !0;

function Cl(e) {
    const t = Bs(e),
        n = e.proxy,
        o = e.ctx;
    Do = !1, t.beforeCreate && br(t.beforeCreate, e, "bc");
    const {
        data: r,
        computed: s,
        methods: i,
        watch: l,
        provide: a,
        inject: f,
        created: u,
        beforeMount: p,
        mounted: g,
        beforeUpdate: _,
        updated: B,
        activated: M,
        deactivated: q,
        beforeDestroy: G,
        beforeUnmount: I,
        destroyed: R,
        unmounted: m,
        render: P,
        renderTracked: W,
        renderTriggered: A,
        errorCaptured: j,
        serverPrefetch: C,
        expose: Y,
        inheritAttrs: re,
        components: z,
        directives: $,
        filters: Z
    } = t;
    if (f && Tl(f, o, null), i)
        for (const L in i) {
            const D = i[L];
            le(D) && (o[L] = D.bind(n))
        }
    if (r) {
        const L = r.call(n, n);
        _e(L) && (e.data = bt(L))
    }
    if (Do = !0, s)
        for (const L in s) {
            const D = s[L],
                Q = le(D) ? D.bind(n, n) : le(D.get) ? D.get.bind(n, n) : ht,
                pe = !le(D) && le(D.set) ? D.set.bind(n) : ht,
                me = ze({
                    get: Q,
                    set: pe
                });
            Object.defineProperty(o, L, {
                enumerable: !0,
                configurable: !0,
                get: () => me.value,
                set: ne => me.value = ne
            })
        }
    if (l)
        for (const L in l) Is(l[L], o, n, L);
    if (a) {
        const L = le(a) ? a.call(n) : a;
        Reflect.ownKeys(L).forEach(D => {
            sl(D, L[D])
        })
    }
    u && br(u, e, "c");

    function U(L, D) {
        oe(D) ? D.forEach(Q => L(Q.bind(n))) : D && L(D.bind(n))
    }
    if (U(vl, p), U(at, g), U(ml, _), U(yl, B), U(pl, M), U(hl, q), U(_l, j), U(wl, W), U(xl, A), U(zs, I), U(ct, m), U(bl, C), oe(Y))
        if (Y.length) {
            const L = e.exposed || (e.exposed = {});
            Y.forEach(D => {
                Object.defineProperty(L, D, {
                    get: () => n[D],
                    set: Q => n[D] = Q,
                    enumerable: !0
                })
            })
        } else e.exposed || (e.exposed = {});
    P && e.render === ht && (e.render = P), re != null && (e.inheritAttrs = re), z && (e.components = z), $ && (e.directives = $), C && Ds(e)
}

function Tl(e, t, n = ht) {
    oe(e) && (e = Oo(e));
    for (const o in e) {
        const r = e[o];
        let s;
        _e(r) ? "default" in r ? s = Nn(r.from || o, r.default, !0) : s = Nn(r.from || o) : s = Nn(r), We(s) ? Object.defineProperty(t, o, {
            enumerable: !0,
            configurable: !0,
            get: () => s.value,
            set: i => s.value = i
        }) : t[o] = s
    }
}

function br(e, t, n) {
    lt(oe(e) ? e.map(o => o.bind(t.proxy)) : e.bind(t.proxy), t, n)
}

function Is(e, t, n, o) {
    let r = o.includes(".") ? Es(n, o) : () => n[o];
    if (De(e)) {
        const s = t[e];
        le(s) && rt(r, s)
    } else if (le(e)) rt(r, e.bind(n));
    else if (_e(e))
        if (oe(e)) e.forEach(s => Is(s, t, n, o));
        else {
            const s = le(e.handler) ? e.handler.bind(n) : t[e.handler];
            le(s) && rt(r, s, e)
        }
}

function Bs(e) {
    const t = e.type,
        {
            mixins: n,
            extends: o
        } = t,
        {
            mixins: r,
            optionsCache: s,
            config: {
                optionMergeStrategies: i
            }
        } = e.appContext,
        l = s.get(t);
    let a;
    return l ? a = l : !r.length && !n && !o ? a = t : (a = {}, r.length && r.forEach(f => Gn(a, f, i, !0)), Gn(a, t, i)), _e(t) && s.set(t, a), a
}

function Gn(e, t, n, o = !1) {
    const {
        mixins: r,
        extends: s
    } = t;
    s && Gn(e, s, n, !0), r && r.forEach(i => Gn(e, i, n, !0));
    for (const i in t)
        if (!(o && i === "expose")) {
            const l = El[i] || n && n[i];
            e[i] = l ? l(e[i], t[i]) : t[i]
        } return e
}
const El = {
    data: xr,
    props: wr,
    emits: wr,
    methods: ln,
    computed: ln,
    beforeCreate: Ve,
    created: Ve,
    beforeMount: Ve,
    mounted: Ve,
    beforeUpdate: Ve,
    updated: Ve,
    beforeDestroy: Ve,
    beforeUnmount: Ve,
    destroyed: Ve,
    unmounted: Ve,
    activated: Ve,
    deactivated: Ve,
    errorCaptured: Ve,
    serverPrefetch: Ve,
    components: ln,
    directives: ln,
    watch: Ll,
    provide: xr,
    inject: Ml
};

function xr(e, t) {
    return t ? e ? function() {
        return Ne(le(e) ? e.call(this, this) : e, le(t) ? t.call(this, this) : t)
    } : t : e
}

function Ml(e, t) {
    return ln(Oo(e), Oo(t))
}

function Oo(e) {
    if (oe(e)) {
        const t = {};
        for (let n = 0; n < e.length; n++) t[e[n]] = e[n];
        return t
    }
    return e
}

function Ve(e, t) {
    return e ? [...new Set([].concat(e, t))] : t
}

function ln(e, t) {
    return e ? Ne(Object.create(null), e, t) : t
}

function wr(e, t) {
    return e ? oe(e) && oe(t) ? [...new Set([...e, ...t])] : Ne(Object.create(null), yr(e), yr(t ?? {})) : t
}

function Ll(e, t) {
    if (!e) return t;
    if (!t) return e;
    const n = Ne(Object.create(null), e);
    for (const o in t) n[o] = Ve(e[o], t[o]);
    return n
}

function Ns() {
    return {
        app: null,
        config: {
            isNativeTag: Xr,
            performance: !1,
            globalProperties: {},
            optionMergeStrategies: {},
            errorHandler: void 0,
            warnHandler: void 0,
            compilerOptions: {}
        },
        mixins: [],
        components: {},
        directives: {},
        provides: Object.create(null),
        optionsCache: new WeakMap,
        propsCache: new WeakMap,
        emitsCache: new WeakMap
    }
}
let Pl = 0;

function Rl(e, t) {
    return function(o, r = null) {
        le(o) || (o = Ne({}, o)), r != null && !_e(r) && (r = null);
        const s = Ns(),
            i = new WeakSet,
            l = [];
        let a = !1;
        const f = s.app = {
            _uid: Pl++,
            _component: o,
            _props: r,
            _container: null,
            _context: s,
            _instance: null,
            version: ca,
            get config() {
                return s.config
            },
            set config(u) {},
            use(u, ...p) {
                return i.has(u) || (u && le(u.install) ? (i.add(u), u.install(f, ...p)) : le(u) && (i.add(u), u(f, ...p))), f
            },
            mixin(u) {
                return s.mixins.includes(u) || s.mixins.push(u), f
            },
            component(u, p) {
                return p ? (s.components[u] = p, f) : s.components[u]
            },
            directive(u, p) {
                return p ? (s.directives[u] = p, f) : s.directives[u]
            },
            mount(u, p, g) {
                if (!a) {
                    const _ = f._ceVNode || Le(o, r);
                    return _.appContext = s, g === !0 ? g = "svg" : g === !1 && (g = void 0), e(_, u, g), a = !0, f._container = u, u.__vue_app__ = f, ao(_.component)
                }
            },
            onUnmount(u) {
                l.push(u)
            },
            unmount() {
                a && (lt(l, f._instance, 16), e(null, f._container), delete f._container.__vue_app__)
            },
            provide(u, p) {
                return s.provides[u] = p, f
            },
            runWithContext(u) {
                const p = Jt;
                Jt = f;
                try {
                    return u()
                } finally {
                    Jt = p
                }
            }
        };
        return f
    }
}
let Jt = null;
const Al = (e, t) => t === "modelValue" || t === "model-value" ? e.modelModifiers : e[`${t}Modifiers`] || e[`${$t(t)}Modifiers`] || e[`${Wt(t)}Modifiers`];

function $l(e, t, ...n) {
    if (e.isUnmounted) return;
    const o = e.vnode.props || Ce;
    let r = n;
    const s = t.startsWith("update:"),
        i = s && Al(o, t.slice(7));
    i && (i.trim && (r = n.map(u => De(u) ? u.trim() : u)), i.number && (r = n.map(yi)));
    let l, a = o[l = po(t)] || o[l = po($t(t))];
    !a && s && (a = o[l = po(Wt(t))]), a && lt(a, e, 6, r);
    const f = o[l + "Once"];
    if (f) {
        if (!e.emitted) e.emitted = {};
        else if (e.emitted[l]) return;
        e.emitted[l] = !0, lt(f, e, 6, r)
    }
}
const Dl = new WeakMap;

function js(e, t, n = !1) {
    const o = n ? Dl : t.emitsCache,
        r = o.get(e);
    if (r !== void 0) return r;
    const s = e.emits;
    let i = {},
        l = !1;
    if (!le(e)) {
        const a = f => {
            const u = js(f, t, !0);
            u && (l = !0, Ne(i, u))
        };
        !n && t.mixins.length && t.mixins.forEach(a), e.extends && a(e.extends), e.mixins && e.mixins.forEach(a)
    }
    return !s && !l ? (_e(e) && o.set(e, null), null) : (oe(s) ? s.forEach(a => i[a] = null) : Ne(i, s), _e(e) && o.set(e, i), i)
}

function io(e, t) {
    return !e || !Qn(t) ? !1 : (t = t.slice(2).replace(/Once$/, ""), we(e, t[0].toLowerCase() + t.slice(1)) || we(e, Wt(t)) || we(e, t))
}

function _r(e) {
    const {
        type: t,
        vnode: n,
        proxy: o,
        withProxy: r,
        propsOptions: [s],
        slots: i,
        attrs: l,
        emit: a,
        render: f,
        renderCache: u,
        props: p,
        data: g,
        setupState: _,
        ctx: B,
        inheritAttrs: M
    } = e, q = Kn(e);
    let G, I;
    try {
        if (n.shapeFlag & 4) {
            const m = r || o,
                P = m;
            G = pt(f.call(P, m, u, p, _, g, B)), I = l
        } else {
            const m = t;
            G = pt(m.length > 1 ? m(p, {
                attrs: l,
                slots: i,
                emit: a
            }) : m(p, null)), I = t.props ? l : Ol(l)
        }
    } catch (m) {
        hn.length = 0, oo(m, e, 1), G = Le(Ge)
    }
    let R = G;
    if (I && M !== !1) {
        const m = Object.keys(I),
            {
                shapeFlag: P
            } = R;
        m.length && P & 7 && (s && m.some(jo) && (I = zl(I, s)), R = Dt(R, I, !1, !0))
    }
    return n.dirs && (R = Dt(R, null, !1, !0), R.dirs = R.dirs ? R.dirs.concat(n.dirs) : n.dirs), n.transition && bn(R, n.transition), G = R, Kn(q), G
}
const Ol = e => {
        let t;
        for (const n in e)(n === "class" || n === "style" || Qn(n)) && ((t || (t = {}))[n] = e[n]);
        return t
    },
    zl = (e, t) => {
        const n = {};
        for (const o in e)(!jo(o) || !(o.slice(9) in t)) && (n[o] = e[o]);
        return n
    };

function Fl(e, t, n) {
    const {
        props: o,
        children: r,
        component: s
    } = e, {
        props: i,
        children: l,
        patchFlag: a
    } = t, f = s.emitsOptions;
    if (t.dirs || t.transition) return !0;
    if (n && a >= 0) {
        if (a & 1024) return !0;
        if (a & 16) return o ? kr(o, i, f) : !!i;
        if (a & 8) {
            const u = t.dynamicProps;
            for (let p = 0; p < u.length; p++) {
                const g = u[p];
                if (Us(i, o, g) && !io(f, g)) return !0
            }
        }
    } else return (r || l) && (!l || !l.$stable) ? !0 : o === i ? !1 : o ? i ? kr(o, i, f) : !0 : !!i;
    return !1
}

function kr(e, t, n) {
    const o = Object.keys(t);
    if (o.length !== Object.keys(e).length) return !0;
    for (let r = 0; r < o.length; r++) {
        const s = o[r];
        if (Us(t, e, s) && !io(n, s)) return !0
    }
    return !1
}

function Us(e, t, n) {
    const o = e[n],
        r = t[n];
    return n === "style" && _e(o) && _e(r) ? !Wo(o, r) : o !== r
}

function Il({
    vnode: e,
    parent: t
}, n) {
    for (; t;) {
        const o = t.subTree;
        if (o.suspense && o.suspense.activeBranch === e && (o.el = e.el), o === e)(e = t.vnode).el = n, t = t.parent;
        else break
    }
}
const Hs = {},
    Ws = () => Object.create(Hs),
    Vs = e => Object.getPrototypeOf(e) === Hs;

function Bl(e, t, n, o = !1) {
    const r = {},
        s = Ws();
    e.propsDefaults = Object.create(null), Ks(e, t, r, s);
    for (const i in e.propsOptions[0]) i in r || (r[i] = void 0);
    n ? e.props = o ? r : qi(r) : e.type.props ? e.props = r : e.props = s, e.attrs = s
}

function Nl(e, t, n, o) {
    const {
        props: r,
        attrs: s,
        vnode: {
            patchFlag: i
        }
    } = e, l = be(r), [a] = e.propsOptions;
    let f = !1;
    if ((o || i > 0) && !(i & 16)) {
        if (i & 8) {
            const u = e.vnode.dynamicProps;
            for (let p = 0; p < u.length; p++) {
                let g = u[p];
                if (io(e.emitsOptions, g)) continue;
                const _ = t[g];
                if (a)
                    if (we(s, g)) _ !== s[g] && (s[g] = _, f = !0);
                    else {
                        const B = $t(g);
                        r[B] = zo(a, l, B, _, e, !1)
                    }
                else _ !== s[g] && (s[g] = _, f = !0)
            }
        }
    } else {
        Ks(e, t, r, s) && (f = !0);
        let u;
        for (const p in l)(!t || !we(t, p) && ((u = Wt(p)) === p || !we(t, u))) && (a ? n && (n[p] !== void 0 || n[u] !== void 0) && (r[p] = zo(a, l, p, void 0, e, !0)) : delete r[p]);
        if (s !== l)
            for (const p in s)(!t || !we(t, p)) && (delete s[p], f = !0)
    }
    f && wt(e.attrs, "set", "")
}

function Ks(e, t, n, o) {
    const [r, s] = e.propsOptions;
    let i = !1,
        l;
    if (t)
        for (let a in t) {
            if (an(a)) continue;
            const f = t[a];
            let u;
            r && we(r, u = $t(a)) ? !s || !s.includes(u) ? n[u] = f : (l || (l = {}))[u] = f : io(e.emitsOptions, a) || (!(a in o) || f !== o[a]) && (o[a] = f, i = !0)
        }
    if (s) {
        const a = be(n),
            f = l || Ce;
        for (let u = 0; u < s.length; u++) {
            const p = s[u];
            n[p] = zo(r, a, p, f[p], e, !we(f, p))
        }
    }
    return i
}

function zo(e, t, n, o, r, s) {
    const i = e[n];
    if (i != null) {
        const l = we(i, "default");
        if (l && o === void 0) {
            const a = i.default;
            if (i.type !== Function && !i.skipFactory && le(a)) {
                const {
                    propsDefaults: f
                } = r;
                if (n in f) o = f[n];
                else {
                    const u = Tn(r);
                    o = f[n] = a.call(null, t), u()
                }
            } else o = a;
            r.ce && r.ce._setProp(n, o)
        }
        i[0] && (s && !l ? o = !1 : i[1] && (o === "" || o === Wt(n)) && (o = !0))
    }
    return o
}
const jl = new WeakMap;

function qs(e, t, n = !1) {
    const o = n ? jl : t.propsCache,
        r = o.get(e);
    if (r) return r;
    const s = e.props,
        i = {},
        l = [];
    let a = !1;
    if (!le(e)) {
        const u = p => {
            a = !0;
            const [g, _] = qs(p, t, !0);
            Ne(i, g), _ && l.push(..._)
        };
        !n && t.mixins.length && t.mixins.forEach(u), e.extends && u(e.extends), e.mixins && e.mixins.forEach(u)
    }
    if (!s && !a) return _e(e) && o.set(e, Gt), Gt;
    if (oe(s))
        for (let u = 0; u < s.length; u++) {
            const p = $t(s[u]);
            Sr(p) && (i[p] = Ce)
        } else if (s)
            for (const u in s) {
                const p = $t(u);
                if (Sr(p)) {
                    const g = s[u],
                        _ = i[p] = oe(g) || le(g) ? {
                            type: g
                        } : Ne({}, g),
                        B = _.type;
                    let M = !1,
                        q = !0;
                    if (oe(B))
                        for (let G = 0; G < B.length; ++G) {
                            const I = B[G],
                                R = le(I) && I.name;
                            if (R === "Boolean") {
                                M = !0;
                                break
                            } else R === "String" && (q = !1)
                        } else M = le(B) && B.name === "Boolean";
                    _[0] = M, _[1] = q, (M || we(_, "default")) && l.push(p)
                }
            }
    const f = [i, l];
    return _e(e) && o.set(e, f), f
}

function Sr(e) {
    return e[0] !== "$" && !an(e)
}
const Qo = e => e === "_" || e === "_ctx" || e === "$stable",
    er = e => oe(e) ? e.map(pt) : [pt(e)],
    Ul = (e, t, n) => {
        if (t._n) return t;
        const o = Ro((...r) => er(t(...r)), n);
        return o._c = !1, o
    },
    Gs = (e, t, n) => {
        const o = e._ctx;
        for (const r in e) {
            if (Qo(r)) continue;
            const s = e[r];
            if (le(s)) t[r] = Ul(r, s, o);
            else if (s != null) {
                const i = er(s);
                t[r] = () => i
            }
        }
    },
    Ys = (e, t) => {
        const n = er(t);
        e.slots.default = () => n
    },
    Xs = (e, t, n) => {
        for (const o in t)(n || !Qo(o)) && (e[o] = t[o])
    },
    Hl = (e, t, n) => {
        const o = e.slots = Ws();
        if (e.vnode.shapeFlag & 32) {
            const r = t._;
            r ? (Xs(o, t, n), n && ns(o, "_", r, !0)) : Gs(t, o)
        } else t && Ys(e, t)
    },
    Wl = (e, t, n) => {
        const {
            vnode: o,
            slots: r
        } = e;
        let s = !0,
            i = Ce;
        if (o.shapeFlag & 32) {
            const l = t._;
            l ? n && l === 1 ? s = !1 : Xs(r, t, n) : (s = !t.$stable, Gs(t, r)), i = t
        } else t && (Ys(e, t), i = {
            default: 1
        });
        if (s)
            for (const l in r) !Qo(l) && i[l] == null && delete r[l]
    },
    Xe = Yl;

function Vl(e) {
    return Kl(e)
}

function Kl(e, t) {
    const n = to();
    n.__VUE__ = !0;
    const {
        insert: o,
        remove: r,
        patchProp: s,
        createElement: i,
        createText: l,
        createComment: a,
        setText: f,
        setElementText: u,
        parentNode: p,
        nextSibling: g,
        setScopeId: _ = ht,
        insertStaticContent: B
    } = e, M = (c, d, h, b = null, x = null, k = null, y = void 0, T = null, S = !!d.dynamicChildren) => {
        if (c === d) return;
        c && !jt(c, d) && (b = Ee(c), ne(c, x, k, !0), c = null), d.patchFlag === -2 && (S = !1, d.dynamicChildren = null);
        const {
            type: w,
            ref: F,
            shapeFlag: E
        } = d;
        switch (w) {
            case lo:
                q(c, d, h, b);
                break;
            case Ge:
                G(c, d, h, b);
                break;
            case jn:
                c == null && I(d, h, b, y);
                break;
            case Qe:
                z(c, d, h, b, x, k, y, T, S);
                break;
            default:
                E & 1 ? P(c, d, h, b, x, k, y, T, S) : E & 6 ? $(c, d, h, b, x, k, y, T, S) : (E & 64 || E & 128) && w.process(c, d, h, b, x, k, y, T, S, he)
        }
        F != null && x ? fn(F, c && c.ref, k, d || c, !d) : F == null && c && c.ref != null && fn(c.ref, null, k, c, !0)
    }, q = (c, d, h, b) => {
        if (c == null) o(d.el = l(d.children), h, b);
        else {
            const x = d.el = c.el;
            d.children !== c.children && f(x, d.children)
        }
    }, G = (c, d, h, b) => {
        c == null ? o(d.el = a(d.children || ""), h, b) : d.el = c.el
    }, I = (c, d, h, b) => {
        [c.el, c.anchor] = B(c.children, d, h, b, c.el, c.anchor)
    }, R = ({
        el: c,
        anchor: d
    }, h, b) => {
        let x;
        for (; c && c !== d;) x = g(c), o(c, h, b), c = x;
        o(d, h, b)
    }, m = ({
        el: c,
        anchor: d
    }) => {
        let h;
        for (; c && c !== d;) h = g(c), r(c), c = h;
        r(d)
    }, P = (c, d, h, b, x, k, y, T, S) => {
        if (d.type === "svg" ? y = "svg" : d.type === "math" && (y = "mathml"), c == null) W(d, h, b, x, k, y, T, S);
        else {
            const w = c.el && c.el._isVueCE ? c.el : null;
            try {
                w && w._beginPatch(), C(c, d, x, k, y, T, S)
            } finally {
                w && w._endPatch()
            }
        }
    }, W = (c, d, h, b, x, k, y, T) => {
        let S, w;
        const {
            props: F,
            shapeFlag: E,
            transition: H,
            dirs: K
        } = c;
        if (S = c.el = i(c.type, k, F && F.is, F), E & 8 ? u(S, c.children) : E & 16 && j(c.children, S, null, b, x, wo(c, k), y, T), K && zt(c, null, b, "created"), A(S, c, c.scopeId, y, b), F) {
            for (const ye in F) ye !== "value" && !an(ye) && s(S, ye, null, F[ye], k, b);
            "value" in F && s(S, "value", null, F.value, k), (w = F.onVnodeBeforeMount) && ut(w, b, c)
        }
        K && zt(c, null, b, "beforeMount");
        const ae = ql(x, H);
        ae && H.beforeEnter(S), o(S, d, h), ((w = F && F.onVnodeMounted) || ae || K) && Xe(() => {
            w && ut(w, b, c), ae && H.enter(S), K && zt(c, null, b, "mounted")
        }, x)
    }, A = (c, d, h, b, x) => {
        if (h && _(c, h), b)
            for (let k = 0; k < b.length; k++) _(c, b[k]);
        if (x) {
            let k = x.subTree;
            if (d === k || ei(k.type) && (k.ssContent === d || k.ssFallback === d)) {
                const y = x.vnode;
                A(c, y, y.scopeId, y.slotScopeIds, x.parent)
            }
        }
    }, j = (c, d, h, b, x, k, y, T, S = 0) => {
        for (let w = S; w < c.length; w++) {
            const F = c[w] = T ? xt(c[w]) : pt(c[w]);
            M(null, F, d, h, b, x, k, y, T)
        }
    }, C = (c, d, h, b, x, k, y) => {
        const T = d.el = c.el;
        let {
            patchFlag: S,
            dynamicChildren: w,
            dirs: F
        } = d;
        S |= c.patchFlag & 16;
        const E = c.props || Ce,
            H = d.props || Ce;
        let K;
        if (h && Ft(h, !1), (K = H.onVnodeBeforeUpdate) && ut(K, h, d, c), F && zt(d, c, h, "beforeUpdate"), h && Ft(h, !0), (E.innerHTML && H.innerHTML == null || E.textContent && H.textContent == null) && u(T, ""), w ? Y(c.dynamicChildren, w, T, h, b, wo(d, x), k) : y || D(c, d, T, null, h, b, wo(d, x), k, !1), S > 0) {
            if (S & 16) re(T, E, H, h, x);
            else if (S & 2 && E.class !== H.class && s(T, "class", null, H.class, x), S & 4 && s(T, "style", E.style, H.style, x), S & 8) {
                const ae = d.dynamicProps;
                for (let ye = 0; ye < ae.length; ye++) {
                    const fe = ae[ye],
                        Oe = E[fe],
                        Be = H[fe];
                    (Be !== Oe || fe === "value") && s(T, fe, Oe, Be, x, h)
                }
            }
            S & 1 && c.children !== d.children && u(T, d.children)
        } else !y && w == null && re(T, E, H, h, x);
        ((K = H.onVnodeUpdated) || F) && Xe(() => {
            K && ut(K, h, d, c), F && zt(d, c, h, "updated")
        }, b)
    }, Y = (c, d, h, b, x, k, y) => {
        for (let T = 0; T < d.length; T++) {
            const S = c[T],
                w = d[T],
                F = S.el && (S.type === Qe || !jt(S, w) || S.shapeFlag & 198) ? p(S.el) : h;
            M(S, w, F, null, b, x, k, y, !0)
        }
    }, re = (c, d, h, b, x) => {
        if (d !== h) {
            if (d !== Ce)
                for (const k in d) !an(k) && !(k in h) && s(c, k, d[k], null, x, b);
            for (const k in h) {
                if (an(k)) continue;
                const y = h[k],
                    T = d[k];
                y !== T && k !== "value" && s(c, k, T, y, x, b)
            }
            "value" in h && s(c, "value", d.value, h.value, x)
        }
    }, z = (c, d, h, b, x, k, y, T, S) => {
        const w = d.el = c ? c.el : l(""),
            F = d.anchor = c ? c.anchor : l("");
        let {
            patchFlag: E,
            dynamicChildren: H,
            slotScopeIds: K
        } = d;
        K && (T = T ? T.concat(K) : K), c == null ? (o(w, h, b), o(F, h, b), j(d.children || [], h, F, x, k, y, T, S)) : E > 0 && E & 64 && H && c.dynamicChildren && c.dynamicChildren.length === H.length ? (Y(c.dynamicChildren, H, h, x, k, y, T), (d.key != null || x && d === x.subTree) && Js(c, d, !0)) : D(c, d, h, F, x, k, y, T, S)
    }, $ = (c, d, h, b, x, k, y, T, S) => {
        d.slotScopeIds = T, c == null ? d.shapeFlag & 512 ? x.ctx.activate(d, h, b, y, S) : Z(d, h, b, x, k, y, S) : ve(c, d, S)
    }, Z = (c, d, h, b, x, k, y) => {
        const T = c.component = na(c, b, x);
        if (ro(c) && (T.ctx.renderer = he), oa(T, !1, y), T.asyncDep) {
            if (x && x.registerDep(T, U, y), !c.el) {
                const S = T.subTree = Le(Ge);
                G(null, S, d, h), c.placeholder = S.el
            }
        } else U(T, c, d, h, x, k, y)
    }, ve = (c, d, h) => {
        const b = d.component = c.component;
        if (Fl(c, d, h))
            if (b.asyncDep && !b.asyncResolved) {
                L(b, d, h);
                return
            } else b.next = d, b.update();
        else d.el = c.el, b.vnode = d
    }, U = (c, d, h, b, x, k, y) => {
        const T = () => {
            if (c.isMounted) {
                let {
                    next: E,
                    bu: H,
                    u: K,
                    parent: ae,
                    vnode: ye
                } = c;
                {
                    const O = Zs(c);
                    if (O) {
                        E && (E.el = ye.el, L(c, E, y)), O.asyncDep.then(() => {
                            Xe(() => {
                                c.isUnmounted || w()
                            }, x)
                        });
                        return
                    }
                }
                let fe = E,
                    Oe;
                Ft(c, !1), E ? (E.el = ye.el, L(c, E, y)) : E = ye, H && ho(H), (Oe = E.props && E.props.onVnodeBeforeUpdate) && ut(Oe, ae, E, ye), Ft(c, !0);
                const Be = _r(c),
                    ie = c.subTree;
                c.subTree = Be, M(ie, Be, p(ie.el), Ee(ie), c, x, k), E.el = Be.el, fe === null && Il(c, Be.el), K && Xe(K, x), (Oe = E.props && E.props.onVnodeUpdated) && Xe(() => ut(Oe, ae, E, ye), x)
            } else {
                let E;
                const {
                    el: H,
                    props: K
                } = d, {
                    bm: ae,
                    m: ye,
                    parent: fe,
                    root: Oe,
                    type: Be
                } = c, ie = dn(d);
                Ft(c, !1), ae && ho(ae), !ie && (E = K && K.onVnodeBeforeMount) && ut(E, fe, d), Ft(c, !0);
                {
                    Oe.ce && Oe.ce._hasShadowRoot() && Oe.ce._injectChildStyle(Be);
                    const O = c.subTree = _r(c);
                    M(null, O, h, b, c, x, k), d.el = O.el
                }
                if (ye && Xe(ye, x), !ie && (E = K && K.onVnodeMounted)) {
                    const O = d;
                    Xe(() => ut(E, fe, O), x)
                }(d.shapeFlag & 256 || fe && dn(fe.vnode) && fe.vnode.shapeFlag & 256) && c.a && Xe(c.a, x), c.isMounted = !0, d = h = b = null
            }
        };
        c.scope.on();
        const S = c.effect = new is(T);
        c.scope.off();
        const w = c.update = S.run.bind(S),
            F = c.job = S.runIfDirty.bind(S);
        F.i = c, F.id = c.uid, S.scheduler = () => Zo(F), Ft(c, !0), w()
    }, L = (c, d, h) => {
        d.component = c;
        const b = c.vnode.props;
        c.vnode = d, c.next = null, Nl(c, d.props, b, h), Wl(c, d.children, h), St(), hr(c), Ct()
    }, D = (c, d, h, b, x, k, y, T, S = !1) => {
        const w = c && c.children,
            F = c ? c.shapeFlag : 0,
            E = d.children,
            {
                patchFlag: H,
                shapeFlag: K
            } = d;
        if (H > 0) {
            if (H & 128) {
                pe(w, E, h, b, x, k, y, T, S);
                return
            } else if (H & 256) {
                Q(w, E, h, b, x, k, y, T, S);
                return
            }
        }
        K & 8 ? (F & 16 && Se(w, x, k), E !== w && u(h, E)) : F & 16 ? K & 16 ? pe(w, E, h, b, x, k, y, T, S) : Se(w, x, k, !0) : (F & 8 && u(h, ""), K & 16 && j(E, h, b, x, k, y, T, S))
    }, Q = (c, d, h, b, x, k, y, T, S) => {
        c = c || Gt, d = d || Gt;
        const w = c.length,
            F = d.length,
            E = Math.min(w, F);
        let H;
        for (H = 0; H < E; H++) {
            const K = d[H] = S ? xt(d[H]) : pt(d[H]);
            M(c[H], K, h, null, x, k, y, T, S)
        }
        w > F ? Se(c, x, k, !0, !1, E) : j(d, h, b, x, k, y, T, S, E)
    }, pe = (c, d, h, b, x, k, y, T, S) => {
        let w = 0;
        const F = d.length;
        let E = c.length - 1,
            H = F - 1;
        for (; w <= E && w <= H;) {
            const K = c[w],
                ae = d[w] = S ? xt(d[w]) : pt(d[w]);
            if (jt(K, ae)) M(K, ae, h, null, x, k, y, T, S);
            else break;
            w++
        }
        for (; w <= E && w <= H;) {
            const K = c[E],
                ae = d[H] = S ? xt(d[H]) : pt(d[H]);
            if (jt(K, ae)) M(K, ae, h, null, x, k, y, T, S);
            else break;
            E--, H--
        }
        if (w > E) {
            if (w <= H) {
                const K = H + 1,
                    ae = K < F ? d[K].el : b;
                for (; w <= H;) M(null, d[w] = S ? xt(d[w]) : pt(d[w]), h, ae, x, k, y, T, S), w++
            }
        } else if (w > H)
            for (; w <= E;) ne(c[w], x, k, !0), w++;
        else {
            const K = w,
                ae = w,
                ye = new Map;
            for (w = ae; w <= H; w++) {
                const J = d[w] = S ? xt(d[w]) : pt(d[w]);
                J.key != null && ye.set(J.key, w)
            }
            let fe, Oe = 0;
            const Be = H - ae + 1;
            let ie = !1,
                O = 0;
            const ee = new Array(Be);
            for (w = 0; w < Be; w++) ee[w] = 0;
            for (w = K; w <= E; w++) {
                const J = c[w];
                if (Oe >= Be) {
                    ne(J, x, k, !0);
                    continue
                }
                let ke;
                if (J.key != null) ke = ye.get(J.key);
                else
                    for (fe = ae; fe <= H; fe++)
                        if (ee[fe - ae] === 0 && jt(J, d[fe])) {
                            ke = fe;
                            break
                        } ke === void 0 ? ne(J, x, k, !0) : (ee[ke - ae] = w + 1, ke >= O ? O = ke : ie = !0, M(J, d[ke], h, null, x, k, y, T, S), Oe++)
            }
            const N = ie ? Gl(ee) : Gt;
            for (fe = N.length - 1, w = Be - 1; w >= 0; w--) {
                const J = ae + w,
                    ke = d[J],
                    Ue = d[J + 1],
                    xe = J + 1 < F ? Ue.el || Qs(Ue) : b;
                ee[w] === 0 ? M(null, ke, h, xe, x, k, y, T, S) : ie && (fe < 0 || w !== N[fe] ? me(ke, h, xe, 2) : fe--)
            }
        }
    }, me = (c, d, h, b, x = null) => {
        const {
            el: k,
            type: y,
            transition: T,
            children: S,
            shapeFlag: w
        } = c;
        if (w & 6) {
            me(c.component.subTree, d, h, b);
            return
        }
        if (w & 128) {
            c.suspense.move(d, h, b);
            return
        }
        if (w & 64) {
            y.move(c, d, h, he);
            return
        }
        if (y === Qe) {
            o(k, d, h);
            for (let E = 0; E < S.length; E++) me(S[E], d, h, b);
            o(c.anchor, d, h);
            return
        }
        if (y === jn) {
            R(c, d, h);
            return
        }
        if (b !== 2 && w & 1 && T)
            if (b === 0) T.beforeEnter(k), o(k, d, h), Xe(() => T.enter(k), x);
            else {
                const {
                    leave: E,
                    delayLeave: H,
                    afterLeave: K
                } = T, ae = () => {
                    c.ctx.isUnmounted ? r(k) : o(k, d, h)
                }, ye = () => {
                    k._isLeaving && k[dt](!0), E(k, () => {
                        ae(), K && K()
                    })
                };
                H ? H(k, ae, ye) : ye()
            }
        else o(k, d, h)
    }, ne = (c, d, h, b = !1, x = !1) => {
        const {
            type: k,
            props: y,
            ref: T,
            children: S,
            dynamicChildren: w,
            shapeFlag: F,
            patchFlag: E,
            dirs: H,
            cacheIndex: K
        } = c;
        if (E === -2 && (x = !1), T != null && (St(), fn(T, null, h, c, !0), Ct()), K != null && (d.renderCache[K] = void 0), F & 256) {
            d.ctx.deactivate(c);
            return
        }
        const ae = F & 1 && H,
            ye = !dn(c);
        let fe;
        if (ye && (fe = y && y.onVnodeBeforeUnmount) && ut(fe, d, c), F & 6) Ie(c.component, h, b);
        else {
            if (F & 128) {
                c.suspense.unmount(h, b);
                return
            }
            ae && zt(c, null, d, "beforeUnmount"), F & 64 ? c.type.remove(c, d, h, he, b) : w && !w.hasOnce && (k !== Qe || E > 0 && E & 64) ? Se(w, d, h, !1, !0) : (k === Qe && E & 384 || !x && F & 16) && Se(S, d, h), b && Pe(c)
        }(ye && (fe = y && y.onVnodeUnmounted) || ae) && Xe(() => {
            fe && ut(fe, d, c), ae && zt(c, null, d, "unmounted")
        }, h)
    }, Pe = c => {
        const {
            type: d,
            el: h,
            anchor: b,
            transition: x
        } = c;
        if (d === Qe) {
            ge(h, b);
            return
        }
        if (d === jn) {
            m(c);
            return
        }
        const k = () => {
            r(h), x && !x.persisted && x.afterLeave && x.afterLeave()
        };
        if (c.shapeFlag & 1 && x && !x.persisted) {
            const {
                leave: y,
                delayLeave: T
            } = x, S = () => y(h, k);
            T ? T(c.el, k, S) : S()
        } else k()
    }, ge = (c, d) => {
        let h;
        for (; c !== d;) h = g(c), r(c), c = h;
        r(d)
    }, Ie = (c, d, h) => {
        const {
            bum: b,
            scope: x,
            job: k,
            subTree: y,
            um: T,
            m: S,
            a: w
        } = c;
        Cr(S), Cr(w), b && ho(b), x.stop(), k && (k.flags |= 8, ne(y, c, d, h)), T && Xe(T, d), Xe(() => {
            c.isUnmounted = !0
        }, d)
    }, Se = (c, d, h, b = !1, x = !1, k = 0) => {
        for (let y = k; y < c.length; y++) ne(c[y], d, h, b, x)
    }, Ee = c => {
        if (c.shapeFlag & 6) return Ee(c.component.subTree);
        if (c.shapeFlag & 128) return c.suspense.next();
        const d = g(c.anchor || c.el),
            h = d && d[cl];
        return h ? g(h) : d
    };
    let Re = !1;
    const ue = (c, d, h) => {
            let b;
            c == null ? d._vnode && (ne(d._vnode, null, null, !0), b = d._vnode.component) : M(d._vnode || null, c, d, null, null, null, h), d._vnode = c, Re || (Re = !0, hr(b), ks(), Re = !1)
        },
        he = {
            p: M,
            um: ne,
            m: me,
            r: Pe,
            mt: Z,
            mc: j,
            pc: D,
            pbc: Y,
            n: Ee,
            o: e
        };
    return {
        render: ue,
        hydrate: void 0,
        createApp: Rl(ue)
    }
}

function wo({
    type: e,
    props: t
}, n) {
    return n === "svg" && e === "foreignObject" || n === "mathml" && e === "annotation-xml" && t && t.encoding && t.encoding.includes("html") ? void 0 : n
}

function Ft({
    effect: e,
    job: t
}, n) {
    n ? (e.flags |= 32, t.flags |= 4) : (e.flags &= -33, t.flags &= -5)
}

function ql(e, t) {
    return (!e || e && !e.pendingBranch) && t && !t.persisted
}

function Js(e, t, n = !1) {
    const o = e.children,
        r = t.children;
    if (oe(o) && oe(r))
        for (let s = 0; s < o.length; s++) {
            const i = o[s];
            let l = r[s];
            l.shapeFlag & 1 && !l.dynamicChildren && ((l.patchFlag <= 0 || l.patchFlag === 32) && (l = r[s] = xt(r[s]), l.el = i.el), !n && l.patchFlag !== -2 && Js(i, l)), l.type === lo && (l.patchFlag === -1 && (l = r[s] = xt(l)), l.el = i.el), l.type === Ge && !l.el && (l.el = i.el)
        }
}

function Gl(e) {
    const t = e.slice(),
        n = [0];
    let o, r, s, i, l;
    const a = e.length;
    for (o = 0; o < a; o++) {
        const f = e[o];
        if (f !== 0) {
            if (r = n[n.length - 1], e[r] < f) {
                t[o] = r, n.push(o);
                continue
            }
            for (s = 0, i = n.length - 1; s < i;) l = s + i >> 1, e[n[l]] < f ? s = l + 1 : i = l;
            f < e[n[s]] && (s > 0 && (t[o] = n[s - 1]), n[s] = o)
        }
    }
    for (s = n.length, i = n[s - 1]; s-- > 0;) n[s] = i, i = t[i];
    return n
}

function Zs(e) {
    const t = e.subTree.component;
    if (t) return t.asyncDep && !t.asyncResolved ? t : Zs(t)
}

function Cr(e) {
    if (e)
        for (let t = 0; t < e.length; t++) e[t].flags |= 8
}

function Qs(e) {
    if (e.placeholder) return e.placeholder;
    const t = e.component;
    return t ? Qs(t.subTree) : null
}
const ei = e => e.__isSuspense;

function Yl(e, t) {
    t && t.pendingBranch ? oe(e) ? t.effects.push(...e) : t.effects.push(e) : rl(e)
}
const Qe = Symbol.for("v-fgt"),
    lo = Symbol.for("v-txt"),
    Ge = Symbol.for("v-cmt"),
    jn = Symbol.for("v-stc"),
    hn = [];
let et = null;

function X(e = !1) {
    hn.push(et = e ? null : [])
}

function Xl() {
    hn.pop(), et = hn[hn.length - 1] || null
}
let xn = 1;

function Yn(e, t = !1) {
    xn += e, e < 0 && et && t && (et.hasOnce = !0)
}

function ti(e) {
    return e.dynamicChildren = xn > 0 ? et || Gt : null, Xl(), xn > 0 && et && et.push(e), e
}

function te(e, t, n, o, r, s) {
    return ti(v(e, t, n, o, r, s, !0))
}

function Zt(e, t, n, o, r) {
    return ti(Le(e, t, n, o, r, !0))
}

function Xn(e) {
    return e ? e.__v_isVNode === !0 : !1
}

function jt(e, t) {
    return e.type === t.type && e.key === t.key
}
const ni = ({
        key: e
    }) => e ?? null,
    Un = ({
        ref: e,
        ref_key: t,
        ref_for: n
    }) => (typeof e == "number" && (e = "" + e), e != null ? De(e) || We(e) || le(e) ? {
        i: nt,
        r: e,
        k: t,
        f: !!n
    } : e : null);

function v(e, t = null, n = null, o = 0, r = null, s = e === Qe ? 0 : 1, i = !1, l = !1) {
    const a = {
        __v_isVNode: !0,
        __v_skip: !0,
        type: e,
        props: t,
        key: t && ni(t),
        ref: t && Un(t),
        scopeId: Cs,
        slotScopeIds: null,
        children: n,
        component: null,
        suspense: null,
        ssContent: null,
        ssFallback: null,
        dirs: null,
        transition: null,
        el: null,
        anchor: null,
        target: null,
        targetStart: null,
        targetAnchor: null,
        staticCount: 0,
        shapeFlag: s,
        patchFlag: o,
        dynamicProps: r,
        dynamicChildren: null,
        appContext: null,
        ctx: nt
    };
    return l ? (tr(a, n), s & 128 && e.normalize(a)) : n && (a.shapeFlag |= De(n) ? 8 : 16), xn > 0 && !i && et && (a.patchFlag > 0 || s & 6) && a.patchFlag !== 32 && et.push(a), a
}
const Le = Jl;

function Jl(e, t = null, n = null, o = 0, r = null, s = !1) {
    if ((!e || e === kl) && (e = Ge), Xn(e)) {
        const l = Dt(e, t, !0);
        return n && tr(l, n), xn > 0 && !s && et && (l.shapeFlag & 6 ? et[et.indexOf(e)] = l : et.push(l)), l.patchFlag = -2, l
    }
    if (la(e) && (e = e.__vccOpts), t) {
        t = Zl(t);
        let {
            class: l,
            style: a
        } = t;
        l && !De(l) && (t.class = de(l)), _e(a) && (Jo(a) && !oe(a) && (a = Ne({}, a)), t.style = kt(a))
    }
    const i = De(e) ? 1 : ei(e) ? 128 : Ms(e) ? 64 : _e(e) ? 4 : le(e) ? 2 : 0;
    return v(e, t, n, o, r, i, s, !0)
}

function Zl(e) {
    return e ? Jo(e) || Vs(e) ? Ne({}, e) : e : null
}

function Dt(e, t, n = !1, o = !1) {
    const {
        props: r,
        ref: s,
        patchFlag: i,
        children: l,
        transition: a
    } = e, f = t ? Ql(r || {}, t) : r, u = {
        __v_isVNode: !0,
        __v_skip: !0,
        type: e.type,
        props: f,
        key: f && ni(f),
        ref: t && t.ref ? n && s ? oe(s) ? s.concat(Un(t)) : [s, Un(t)] : Un(t) : s,
        scopeId: e.scopeId,
        slotScopeIds: e.slotScopeIds,
        children: l,
        target: e.target,
        targetStart: e.targetStart,
        targetAnchor: e.targetAnchor,
        staticCount: e.staticCount,
        shapeFlag: e.shapeFlag,
        patchFlag: t && e.type !== Qe ? i === -1 ? 16 : i | 16 : i,
        dynamicProps: e.dynamicProps,
        dynamicChildren: e.dynamicChildren,
        appContext: e.appContext,
        dirs: e.dirs,
        transition: a,
        component: e.component,
        suspense: e.suspense,
        ssContent: e.ssContent && Dt(e.ssContent),
        ssFallback: e.ssFallback && Dt(e.ssFallback),
        placeholder: e.placeholder,
        el: e.el,
        anchor: e.anchor,
        ctx: e.ctx,
        ce: e.ce
    };
    return a && o && bn(u, a.clone(u)), u
}

function oi(e = " ", t = 0) {
    return Le(lo, null, e, t)
}

function Fo(e, t) {
    const n = Le(jn, null, e);
    return n.staticCount = t, n
}

function $e(e = "", t = !1) {
    return t ? (X(), Zt(Ge, null, e)) : Le(Ge, null, e)
}

function pt(e) {
    return e == null || typeof e == "boolean" ? Le(Ge) : oe(e) ? Le(Qe, null, e.slice()) : Xn(e) ? xt(e) : Le(lo, null, String(e))
}

function xt(e) {
    return e.el === null && e.patchFlag !== -1 || e.memo ? e : Dt(e)
}

function tr(e, t) {
    let n = 0;
    const {
        shapeFlag: o
    } = e;
    if (t == null) t = null;
    else if (oe(t)) n = 16;
    else if (typeof t == "object")
        if (o & 65) {
            const r = t.default;
            r && (r._c && (r._d = !1), tr(e, r()), r._c && (r._d = !0));
            return
        } else {
            n = 32;
            const r = t._;
            !r && !Vs(t) ? t._ctx = nt : r === 3 && nt && (nt.slots._ === 1 ? t._ = 1 : (t._ = 2, e.patchFlag |= 1024))
        }
    else le(t) ? (t = {
        default: t,
        _ctx: nt
    }, n = 32) : (t = String(t), o & 64 ? (n = 16, t = [oi(t)]) : n = 8);
    e.children = t, e.shapeFlag |= n
}

function Ql(...e) {
    const t = {};
    for (let n = 0; n < e.length; n++) {
        const o = e[n];
        for (const r in o)
            if (r === "class") t.class !== o.class && (t.class = de([t.class, o.class]));
            else if (r === "style") t.style = kt([t.style, o.style]);
        else if (Qn(r)) {
            const s = t[r],
                i = o[r];
            i && s !== i && !(oe(s) && s.includes(i)) && (t[r] = s ? [].concat(s, i) : i)
        } else r !== "" && (t[r] = o[r])
    }
    return t
}

function ut(e, t, n, o = null) {
    lt(e, t, 7, [n, o])
}
const ea = Ns();
let ta = 0;

function na(e, t, n) {
    const o = e.type,
        r = (t ? t.appContext : e.appContext) || ea,
        s = {
            uid: ta++,
            vnode: e,
            type: o,
            parent: t,
            appContext: r,
            root: null,
            next: null,
            subTree: null,
            effect: null,
            update: null,
            job: null,
            scope: new Ei(!0),
            render: null,
            proxy: null,
            exposed: null,
            exposeProxy: null,
            withProxy: null,
            provides: t ? t.provides : Object.create(r.provides),
            ids: t ? t.ids : ["", 0, 0],
            accessCache: null,
            renderCache: [],
            components: null,
            directives: null,
            propsOptions: qs(o, r),
            emitsOptions: js(o, r),
            emit: null,
            emitted: null,
            propsDefaults: Ce,
            inheritAttrs: o.inheritAttrs,
            ctx: Ce,
            data: Ce,
            props: Ce,
            attrs: Ce,
            slots: Ce,
            refs: Ce,
            setupState: Ce,
            setupContext: null,
            suspense: n,
            suspenseId: n ? n.pendingId : 0,
            asyncDep: null,
            asyncResolved: !1,
            isMounted: !1,
            isUnmounted: !1,
            isDeactivated: !1,
            bc: null,
            c: null,
            bm: null,
            m: null,
            bu: null,
            u: null,
            um: null,
            bum: null,
            da: null,
            a: null,
            rtg: null,
            rtc: null,
            ec: null,
            sp: null
        };
    return s.ctx = {
        _: s
    }, s.root = t ? t.root : s, s.emit = $l.bind(null, s), e.ce && e.ce(s), s
}
let Ye = null;
const ri = () => Ye || nt;
let Jn, Io;
{
    const e = to(),
        t = (n, o) => {
            let r;
            return (r = e[n]) || (r = e[n] = []), r.push(o), s => {
                r.length > 1 ? r.forEach(i => i(s)) : r[0](s)
            }
        };
    Jn = t("__VUE_INSTANCE_SETTERS__", n => Ye = n), Io = t("__VUE_SSR_SETTERS__", n => wn = n)
}
const Tn = e => {
        const t = Ye;
        return Jn(e), e.scope.on(), () => {
            e.scope.off(), Jn(t)
        }
    },
    Tr = () => {
        Ye && Ye.scope.off(), Jn(null)
    };

function si(e) {
    return e.vnode.shapeFlag & 4
}
let wn = !1;

function oa(e, t = !1, n = !1) {
    t && Io(t);
    const {
        props: o,
        children: r
    } = e.vnode, s = si(e);
    Bl(e, o, s, t), Hl(e, r, n || t);
    const i = s ? ra(e, t) : void 0;
    return t && Io(!1), i
}

function ra(e, t) {
    const n = e.type;
    e.accessCache = Object.create(null), e.proxy = new Proxy(e.ctx, Sl);
    const {
        setup: o
    } = n;
    if (o) {
        St();
        const r = e.setupContext = o.length > 1 ? ia(e) : null,
            s = Tn(e),
            i = Cn(o, e, 0, [e.props, r]),
            l = Zr(i);
        if (Ct(), s(), (l || e.sp) && !dn(e) && Ds(e), l) {
            if (i.then(Tr, Tr), t) return i.then(a => {
                Er(e, a)
            }).catch(a => {
                oo(a, e, 0)
            });
            e.asyncDep = i
        } else Er(e, i)
    } else ii(e)
}

function Er(e, t, n) {
    le(t) ? e.type.__ssrInlineRender ? e.ssrRender = t : e.render = t : _e(t) && (e.setupState = xs(t)), ii(e)
}

function ii(e, t, n) {
    const o = e.type;
    e.render || (e.render = o.render || ht);
    {
        const r = Tn(e);
        St();
        try {
            Cl(e)
        } finally {
            Ct(), r()
        }
    }
}
const sa = {
    get(e, t) {
        return He(e, "get", ""), e[t]
    }
};

function ia(e) {
    const t = n => {
        e.exposed = n || {}
    };
    return {
        attrs: new Proxy(e.attrs, sa),
        slots: e.slots,
        emit: e.emit,
        expose: t
    }
}

function ao(e) {
    return e.exposed ? e.exposeProxy || (e.exposeProxy = new Proxy(xs(Gi(e.exposed)), {
        get(t, n) {
            if (n in t) return t[n];
            if (n in pn) return pn[n](e)
        },
        has(t, n) {
            return n in t || n in pn
        }
    })) : e.proxy
}

function la(e) {
    return le(e) && "__vccOpts" in e
}
const ze = (e, t) => Qi(e, t, wn);

function aa(e, t, n) {
    try {
        Yn(-1);
        const o = arguments.length;
        return o === 2 ? _e(t) && !oe(t) ? Xn(t) ? Le(e, null, [t]) : Le(e, t) : Le(e, null, t) : (o > 3 ? n = Array.prototype.slice.call(arguments, 2) : o === 3 && Xn(n) && (n = [n]), Le(e, t, n))
    } finally {
        Yn(1)
    }
}
const ca = "3.5.28";
/**
 * @vue/runtime-dom v3.5.28
 * (c) 2018-present Yuxi (Evan) You and Vue contributors
 * @license MIT
 **/
let Bo;
const Mr = typeof window < "u" && window.trustedTypes;
if (Mr) try {
    Bo = Mr.createPolicy("vue", {
        createHTML: e => e
    })
} catch {}
const li = Bo ? e => Bo.createHTML(e) : e => e,
    ua = "http://www.w3.org/2000/svg",
    fa = "http://www.w3.org/1998/Math/MathML",
    yt = typeof document < "u" ? document : null,
    Lr = yt && yt.createElement("template"),
    da = {
        insert: (e, t, n) => {
            t.insertBefore(e, n || null)
        },
        remove: e => {
            const t = e.parentNode;
            t && t.removeChild(e)
        },
        createElement: (e, t, n, o) => {
            const r = t === "svg" ? yt.createElementNS(ua, e) : t === "mathml" ? yt.createElementNS(fa, e) : n ? yt.createElement(e, {
                is: n
            }) : yt.createElement(e);
            return e === "select" && o && o.multiple != null && r.setAttribute("multiple", o.multiple), r
        },
        createText: e => yt.createTextNode(e),
        createComment: e => yt.createComment(e),
        setText: (e, t) => {
            e.nodeValue = t
        },
        setElementText: (e, t) => {
            e.textContent = t
        },
        parentNode: e => e.parentNode,
        nextSibling: e => e.nextSibling,
        querySelector: e => yt.querySelector(e),
        setScopeId(e, t) {
            e.setAttribute(t, "")
        },
        insertStaticContent(e, t, n, o, r, s) {
            const i = n ? n.previousSibling : t.lastChild;
            if (r && (r === s || r.nextSibling))
                for (; t.insertBefore(r.cloneNode(!0), n), !(r === s || !(r = r.nextSibling)););
            else {
                Lr.innerHTML = li(o === "svg" ? `<svg>${e}</svg>` : o === "mathml" ? `<math>${e}</math>` : e);
                const l = Lr.content;
                if (o === "svg" || o === "mathml") {
                    const a = l.firstChild;
                    for (; a.firstChild;) l.appendChild(a.firstChild);
                    l.removeChild(a)
                }
                t.insertBefore(l, n)
            }
            return [i ? i.nextSibling : t.firstChild, n ? n.previousSibling : t.lastChild]
        }
    },
    Lt = "transition",
    rn = "animation",
    _n = Symbol("_vtc"),
    ai = {
        name: String,
        type: String,
        css: {
            type: Boolean,
            default: !0
        },
        duration: [String, Number, Object],
        enterFromClass: String,
        enterActiveClass: String,
        enterToClass: String,
        appearFromClass: String,
        appearActiveClass: String,
        appearToClass: String,
        leaveFromClass: String,
        leaveActiveClass: String,
        leaveToClass: String
    },
    pa = Ne({}, Ls, ai),
    ha = e => (e.displayName = "Transition", e.props = pa, e),
    Pr = ha((e, {
        slots: t
    }) => aa(dl, ga(e), t)),
    It = (e, t = []) => {
        oe(e) ? e.forEach(n => n(...t)) : e && e(...t)
    },
    Rr = e => e ? oe(e) ? e.some(t => t.length > 1) : e.length > 1 : !1;

function ga(e) {
    const t = {};
    for (const z in e) z in ai || (t[z] = e[z]);
    if (e.css === !1) return t;
    const {
        name: n = "v",
        type: o,
        duration: r,
        enterFromClass: s = `${n}-enter-from`,
        enterActiveClass: i = `${n}-enter-active`,
        enterToClass: l = `${n}-enter-to`,
        appearFromClass: a = s,
        appearActiveClass: f = i,
        appearToClass: u = l,
        leaveFromClass: p = `${n}-leave-from`,
        leaveActiveClass: g = `${n}-leave-active`,
        leaveToClass: _ = `${n}-leave-to`
    } = e, B = va(r), M = B && B[0], q = B && B[1], {
        onBeforeEnter: G,
        onEnter: I,
        onEnterCancelled: R,
        onLeave: m,
        onLeaveCancelled: P,
        onBeforeAppear: W = G,
        onAppear: A = I,
        onAppearCancelled: j = R
    } = t, C = (z, $, Z, ve) => {
        z._enterCancelled = ve, Bt(z, $ ? u : l), Bt(z, $ ? f : i), Z && Z()
    }, Y = (z, $) => {
        z._isLeaving = !1, Bt(z, p), Bt(z, _), Bt(z, g), $ && $()
    }, re = z => ($, Z) => {
        const ve = z ? A : I,
            U = () => C($, z, Z);
        It(ve, [$, U]), Ar(() => {
            Bt($, z ? a : s), mt($, z ? u : l), Rr(ve) || $r($, o, M, U)
        })
    };
    return Ne(t, {
        onBeforeEnter(z) {
            It(G, [z]), mt(z, s), mt(z, i)
        },
        onBeforeAppear(z) {
            It(W, [z]), mt(z, a), mt(z, f)
        },
        onEnter: re(!1),
        onAppear: re(!0),
        onLeave(z, $) {
            z._isLeaving = !0;
            const Z = () => Y(z, $);
            mt(z, p), z._enterCancelled ? (mt(z, g), zr(z)) : (zr(z), mt(z, g)), Ar(() => {
                z._isLeaving && (Bt(z, p), mt(z, _), Rr(m) || $r(z, o, q, Z))
            }), It(m, [z, Z])
        },
        onEnterCancelled(z) {
            C(z, !1, void 0, !0), It(R, [z])
        },
        onAppearCancelled(z) {
            C(z, !0, void 0, !0), It(j, [z])
        },
        onLeaveCancelled(z) {
            Y(z), It(P, [z])
        }
    })
}

function va(e) {
    if (e == null) return null;
    if (_e(e)) return [_o(e.enter), _o(e.leave)];
    {
        const t = _o(e);
        return [t, t]
    }
}

function _o(e) {
    return bi(e)
}

function mt(e, t) {
    t.split(/\s+/).forEach(n => n && e.classList.add(n)), (e[_n] || (e[_n] = new Set)).add(t)
}

function Bt(e, t) {
    t.split(/\s+/).forEach(o => o && e.classList.remove(o));
    const n = e[_n];
    n && (n.delete(t), n.size || (e[_n] = void 0))
}

function Ar(e) {
    requestAnimationFrame(() => {
        requestAnimationFrame(e)
    })
}
let ma = 0;

function $r(e, t, n, o) {
    const r = e._endId = ++ma,
        s = () => {
            r === e._endId && o()
        };
    if (n != null) return setTimeout(s, n);
    const {
        type: i,
        timeout: l,
        propCount: a
    } = ya(e, t);
    if (!i) return o();
    const f = i + "end";
    let u = 0;
    const p = () => {
            e.removeEventListener(f, g), s()
        },
        g = _ => {
            _.target === e && ++u >= a && p()
        };
    setTimeout(() => {
        u < a && p()
    }, l + 1), e.addEventListener(f, g)
}

function ya(e, t) {
    const n = window.getComputedStyle(e),
        o = B => (n[B] || "").split(", "),
        r = o(`${Lt}Delay`),
        s = o(`${Lt}Duration`),
        i = Dr(r, s),
        l = o(`${rn}Delay`),
        a = o(`${rn}Duration`),
        f = Dr(l, a);
    let u = null,
        p = 0,
        g = 0;
    t === Lt ? i > 0 && (u = Lt, p = i, g = s.length) : t === rn ? f > 0 && (u = rn, p = f, g = a.length) : (p = Math.max(i, f), u = p > 0 ? i > f ? Lt : rn : null, g = u ? u === Lt ? s.length : a.length : 0);
    const _ = u === Lt && /\b(?:transform|all)(?:,|$)/.test(o(`${Lt}Property`).toString());
    return {
        type: u,
        timeout: p,
        propCount: g,
        hasTransform: _
    }
}

function Dr(e, t) {
    for (; e.length < t.length;) e = e.concat(e);
    return Math.max(...t.map((n, o) => Or(n) + Or(e[o])))
}

function Or(e) {
    return e === "auto" ? 0 : Number(e.slice(0, -1).replace(",", ".")) * 1e3
}

function zr(e) {
    return (e ? e.ownerDocument : document).body.offsetHeight
}

function ba(e, t, n) {
    const o = e[_n];
    o && (t = (t ? [t, ...o] : [...o]).join(" ")), t == null ? e.removeAttribute("class") : n ? e.setAttribute("class", t) : e.className = t
}
const Zn = Symbol("_vod"),
    ci = Symbol("_vsh"),
    kn = {
        name: "show",
        beforeMount(e, {
            value: t
        }, {
            transition: n
        }) {
            e[Zn] = e.style.display === "none" ? "" : e.style.display, n && t ? n.beforeEnter(e) : sn(e, t)
        },
        mounted(e, {
            value: t
        }, {
            transition: n
        }) {
            n && t && n.enter(e)
        },
        updated(e, {
            value: t,
            oldValue: n
        }, {
            transition: o
        }) {
            !t != !n && (o ? t ? (o.beforeEnter(e), sn(e, !0), o.enter(e)) : o.leave(e, () => {
                sn(e, !1)
            }) : sn(e, t))
        },
        beforeUnmount(e, {
            value: t
        }) {
            sn(e, t)
        }
    };

function sn(e, t) {
    e.style.display = t ? e[Zn] : "none", e[ci] = !t
}
const xa = Symbol(""),
    wa = /(?:^|;)\s*display\s*:/;

function _a(e, t, n) {
    const o = e.style,
        r = De(n);
    let s = !1;
    if (n && !r) {
        if (t)
            if (De(t))
                for (const i of t.split(";")) {
                    const l = i.slice(0, i.indexOf(":")).trim();
                    n[l] == null && Hn(o, l, "")
                } else
                    for (const i in t) n[i] == null && Hn(o, i, "");
        for (const i in n) i === "display" && (s = !0), Hn(o, i, n[i])
    } else if (r) {
        if (t !== n) {
            const i = o[xa];
            i && (n += ";" + i), o.cssText = n, s = wa.test(n)
        }
    } else t && e.removeAttribute("style");
    Zn in e && (e[Zn] = s ? o.display : "", e[ci] && (o.display = "none"))
}
const Fr = /\s*!important$/;

function Hn(e, t, n) {
    if (oe(n)) n.forEach(o => Hn(e, t, o));
    else if (n == null && (n = ""), t.startsWith("--")) e.setProperty(t, n);
    else {
        const o = ka(e, t);
        Fr.test(n) ? e.setProperty(Wt(o), n.replace(Fr, ""), "important") : e[o] = n
    }
}
const Ir = ["Webkit", "Moz", "ms"],
    ko = {};

function ka(e, t) {
    const n = ko[t];
    if (n) return n;
    let o = $t(t);
    if (o !== "filter" && o in e) return ko[t] = o;
    o = ts(o);
    for (let r = 0; r < Ir.length; r++) {
        const s = Ir[r] + o;
        if (s in e) return ko[t] = s
    }
    return t
}
const Br = "http://www.w3.org/1999/xlink";

function Nr(e, t, n, o, r, s = Ci(t)) {
    o && t.startsWith("xlink:") ? n == null ? e.removeAttributeNS(Br, t.slice(6, t.length)) : e.setAttributeNS(Br, t, n) : n == null || s && !os(n) ? e.removeAttribute(t) : e.setAttribute(t, s ? "" : gt(n) ? String(n) : n)
}

function jr(e, t, n, o, r) {
    if (t === "innerHTML" || t === "textContent") {
        n != null && (e[t] = t === "innerHTML" ? li(n) : n);
        return
    }
    const s = e.tagName;
    if (t === "value" && s !== "PROGRESS" && !s.includes("-")) {
        const l = s === "OPTION" ? e.getAttribute("value") || "" : e.value,
            a = n == null ? e.type === "checkbox" ? "on" : "" : String(n);
        (l !== a || !("_value" in e)) && (e.value = a), n == null && e.removeAttribute(t), e._value = n;
        return
    }
    let i = !1;
    if (n === "" || n == null) {
        const l = typeof e[t];
        l === "boolean" ? n = os(n) : n == null && l === "string" ? (n = "", i = !0) : l === "number" && (n = 0, i = !0)
    }
    try {
        e[t] = n
    } catch {}
    i && e.removeAttribute(r || t)
}

function Sa(e, t, n, o) {
    e.addEventListener(t, n, o)
}

function Ca(e, t, n, o) {
    e.removeEventListener(t, n, o)
}
const Ur = Symbol("_vei");

function Ta(e, t, n, o, r = null) {
    const s = e[Ur] || (e[Ur] = {}),
        i = s[t];
    if (o && i) i.value = o;
    else {
        const [l, a] = Ea(t);
        if (o) {
            const f = s[t] = Pa(o, r);
            Sa(e, l, f, a)
        } else i && (Ca(e, l, i, a), s[t] = void 0)
    }
}
const Hr = /(?:Once|Passive|Capture)$/;

function Ea(e) {
    let t;
    if (Hr.test(e)) {
        t = {};
        let o;
        for (; o = e.match(Hr);) e = e.slice(0, e.length - o[0].length), t[o[0].toLowerCase()] = !0
    }
    return [e[2] === ":" ? e.slice(3) : Wt(e.slice(2)), t]
}
let So = 0;
const Ma = Promise.resolve(),
    La = () => So || (Ma.then(() => So = 0), So = Date.now());

function Pa(e, t) {
    const n = o => {
        if (!o._vts) o._vts = Date.now();
        else if (o._vts <= n.attached) return;
        lt(Ra(o, n.value), t, 5, [o])
    };
    return n.value = e, n.attached = La(), n
}

function Ra(e, t) {
    if (oe(t)) {
        const n = e.stopImmediatePropagation;
        return e.stopImmediatePropagation = () => {
            n.call(e), e._stopped = !0
        }, t.map(o => r => !r._stopped && o && o(r))
    } else return t
}
const Wr = e => e.charCodeAt(0) === 111 && e.charCodeAt(1) === 110 && e.charCodeAt(2) > 96 && e.charCodeAt(2) < 123,
    Aa = (e, t, n, o, r, s) => {
        const i = r === "svg";
        t === "class" ? ba(e, o, i) : t === "style" ? _a(e, n, o) : Qn(t) ? jo(t) || Ta(e, t, n, o, s) : (t[0] === "." ? (t = t.slice(1), !0) : t[0] === "^" ? (t = t.slice(1), !1) : $a(e, t, o, i)) ? (jr(e, t, o), !e.tagName.includes("-") && (t === "value" || t === "checked" || t === "selected") && Nr(e, t, o, i, s, t !== "value")) : e._isVueCE && (/[A-Z]/.test(t) || !De(o)) ? jr(e, $t(t), o, s, t) : (t === "true-value" ? e._trueValue = o : t === "false-value" && (e._falseValue = o), Nr(e, t, o, i))
    };

function $a(e, t, n, o) {
    if (o) return !!(t === "innerHTML" || t === "textContent" || t in e && Wr(t) && le(n));
    if (t === "spellcheck" || t === "draggable" || t === "translate" || t === "autocorrect" || t === "sandbox" && e.tagName === "IFRAME" || t === "form" || t === "list" && e.tagName === "INPUT" || t === "type" && e.tagName === "TEXTAREA") return !1;
    if (t === "width" || t === "height") {
        const r = e.tagName;
        if (r === "IMG" || r === "VIDEO" || r === "CANVAS" || r === "SOURCE") return !1
    }
    return Wr(t) && De(n) ? !1 : t in e
}
const Da = ["ctrl", "shift", "alt", "meta"],
    Oa = {
        stop: e => e.stopPropagation(),
        prevent: e => e.preventDefault(),
        self: e => e.target !== e.currentTarget,
        ctrl: e => !e.ctrlKey,
        shift: e => !e.shiftKey,
        alt: e => !e.altKey,
        meta: e => !e.metaKey,
        left: e => "button" in e && e.button !== 0,
        middle: e => "button" in e && e.button !== 1,
        right: e => "button" in e && e.button !== 2,
        exact: (e, t) => Da.some(n => e[`${n}Key`] && !t.includes(n))
    },
    Ke = (e, t) => {
        if (!e) return e;
        const n = e._withMods || (e._withMods = {}),
            o = t.join(".");
        return n[o] || (n[o] = ((r, ...s) => {
            for (let i = 0; i < t.length; i++) {
                const l = Oa[t[i]];
                if (l && l(r, t)) return
            }
            return e(r, ...s)
        }))
    },
    za = Ne({
        patchProp: Aa
    }, da);
let Vr;

function Fa() {
    return Vr || (Vr = Vl(za))
}
const Ia = ((...e) => {
    const t = Fa().createApp(...e),
        {
            mount: n
        } = t;
    return t.mount = o => {
        const r = Na(o);
        if (!r) return;
        const s = t._component;
        !le(s) && !s.render && !s.template && (s.template = r.innerHTML), r.nodeType === 1 && (r.textContent = "");
        const i = n(r, !1, Ba(r));
        return r instanceof Element && (r.removeAttribute("v-cloak"), r.setAttribute("data-v-app", "")), i
    }, t
});

function Ba(e) {
    if (e instanceof SVGElement) return "svg";
    if (typeof MathMLElement == "function" && e instanceof MathMLElement) return "mathml"
}

function Na(e) {
    return De(e) ? document.querySelector(e) : e
}
const ja = {
        class: "absolute inset-0 flex flex-col items-center justify-center bg-zinc-950 z-30 px-8"
    },
    Ua = {
        class: "text-center space-y-4 w-full max-w-[220px]"
    },
    Ha = {
        class: "font-['Press_Start_2P'] text-zinc-400 text-[10px] sm:text-[12px] tracking-wider"
    },
    Wa = {
        class: "w-full bg-zinc-900 border-2 border-zinc-600 p-[2px]"
    },
    Va = {
        class: "flex gap-[1px]"
    },
    Ka = {
        key: 0,
        class: "text-zinc-500 text-[8px] sm:text-[9px] font-mono tracking-wider mt-2 break-words"
    },
    qa = 100,
    Kr = 16,
    Ga = {
        __name: "LoadingOverlay",
        props: {
            text: {
                type: String,
                default: ""
            },
            isError: {
                type: Boolean,
                default: !1
            },
            isInQueue: {
                type: Boolean,
                default: !1
            }
        },
        setup(e) {
            const t = e,
                n = V(0);
            let o = null,
                r = null;
            rt(() => t.isError, l => {
                l ? i() : s()
            });

            function s() {
                if (o) return;
                const l = 3e3,
                    a = 30,
                    u = 100 / (l / a);
                let p = n.value,
                    g = !1;
                o = setInterval(() => {
                    g || (p += u, p >= 100 ? (n.value = 100, g = !0, r = setTimeout(() => {
                        p = 0, g = !1, r = null
                    }, qa)) : n.value = Math.floor(p))
                }, a)
            }

            function i() {
                o && (clearInterval(o), o = null), r && (clearTimeout(r), r = null)
            }
            return at(() => {
                t.isError || s()
            }), ct(() => {
                i()
            }), (l, a) => (X(), te("div", ja, [v("div", Ua, [v("div", Ha, Fe(e.isInQueue ? "IN QUEUE" : "LOADING"), 1), v("div", Wa, [v("div", Va, [(X(), te(Qe, null, Fs(Kr, f => v("div", {
                key: f,
                class: "flex-1 h-2 transition-all duration-75",
                style: kt({
                    backgroundColor: f - 1 < Math.floor(n.value / 100 * Kr) ? "#9ca3af" : "#27272a"
                })
            }, null, 4)), 64))])]), e.text ? (X(), te("div", Ka, Fe(e.text), 1)) : $e("", !0)])]))
        }
    },
    Ya = {
        class: "relative rounded-lg overflow-hidden border border-zinc-500/30 bg-zinc-900/80 backdrop-blur-sm shadow-lg"
    },
    Xa = {
        class: "relative w-full aspect-[832/480]"
    },
    Ja = ["src"],
    Za = {
        key: 1,
        class: "w-full h-full flex items-center justify-center text-zinc-500 text-xs font-mono"
    },
    Qa = {
        key: 2,
        class: "absolute top-1 right-1 px-1.5 py-0.5 rounded bg-black/60 text-white text-[10px] font-mono pointer-events-none"
    },
    ec = .2,
    tc = {
        __name: "DebugRenderPanel",
        props: {
            frameSrc: {
                type: String,
                default: ""
            },
            frameIndex: {
                type: Number,
                default: -1
            }
        },
        setup(e) {
            const t = V(!1),
                n = V(null),
                o = V(!1),
                r = V(null),
                s = V(null);
            let i = {
                    x: 0,
                    y: 0
                },
                l = {
                    x: 0,
                    y: 0
                };
            const a = V(null),
                f = V(!1);
            let u = {
                    x: 0,
                    y: 0
                },
                p = 0;

            function g(R) {
                R.button === 0 && (R.preventDefault(), R.stopPropagation(), o.value = !0, i = {
                    x: R.clientX,
                    y: R.clientY
                }, l = {
                    x: r.value,
                    y: s.value
                }, window.addEventListener("pointermove", _), window.addEventListener("pointerup", B))
            }

            function _(R) {
                o.value && (r.value = l.x + R.clientX - i.x, s.value = l.y + R.clientY - i.y)
            }

            function B() {
                o.value = !1, window.removeEventListener("pointermove", _), window.removeEventListener("pointerup", B)
            }

            function M(R) {
                R.button === 0 && (R.preventDefault(), R.stopPropagation(), f.value = !0, u = {
                    x: R.clientX,
                    y: R.clientY
                }, p = a.value, window.addEventListener("pointermove", q), window.addEventListener("pointerup", G))
            }

            function q(R) {
                if (!f.value) return;
                const m = R.clientX - u.x,
                    P = R.clientY - u.y,
                    W = (m + P) / 2;
                a.value = Math.max(120, Math.min(window.innerWidth * .8, p + W))
            }

            function G() {
                f.value = !1, window.removeEventListener("pointermove", q), window.removeEventListener("pointerup", G)
            }

            function I(R) {
                R.stopPropagation(), t.value = !t.value
            }
            return at(() => {
                const R = window.innerWidth * ec;
                a.value = R, r.value = window.innerWidth - R - 16, s.value = window.innerHeight - 16, requestAnimationFrame(() => {
                    const m = n.value;
                    if (m) {
                        const P = m.getBoundingClientRect();
                        s.value = window.innerHeight - P.height - 16
                    }
                })
            }), ct(() => {
                window.removeEventListener("pointermove", _), window.removeEventListener("pointerup", B), window.removeEventListener("pointermove", q), window.removeEventListener("pointerup", G)
            }), (R, m) => (X(), te("div", {
                ref_key: "panelRef",
                ref: n,
                class: "hidden md:block z-50",
                style: kt({
                    position: "fixed",
                    left: r.value !== null ? r.value + "px" : "auto",
                    top: s.value !== null ? s.value + "px" : "auto",
                    width: t.value ? "auto" : a.value !== null ? a.value + "px" : "auto",
                    cursor: o.value ? "grabbing" : "auto",
                    userSelect: "none"
                })
            }, [yn(v("div", Ya, [v("div", {
                class: "flex items-center justify-between px-2 py-1 bg-zinc-800/90 cursor-grab active:cursor-grabbing select-none",
                onPointerdown: g
            }, [m[0] || (m[0] = v("div", {
                class: "flex items-center gap-1.5"
            }, [v("div", {
                class: "px-1.5 py-0.5 rounded bg-red-600/80 text-[9px] font-mono font-bold text-white tracking-wider uppercase"
            }, " RENDER ")], -1)), v("div", {
                class: "flex items-center gap-1"
            }, [v("button", {
                class: "w-5 h-5 rounded flex items-center justify-center text-zinc-400 hover:text-white hover:bg-zinc-700 transition-colors text-[10px]",
                onClick: I,
                title: "Collapse"
            }, " — ")])], 32), v("div", Xa, [e.frameSrc ? (X(), te("img", {
                key: 0,
                src: e.frameSrc,
                alt: "Render frame",
                draggable: "false",
                class: "w-full h-full object-contain block select-none",
                style: {
                    "-webkit-user-drag": "none"
                }
            }, null, 8, Ja)) : (X(), te("div", Za, " Waiting for render data… ")), e.frameIndex >= 0 ? (X(), te("div", Qa, " F" + Fe(e.frameIndex), 1)) : $e("", !0)]), v("div", {
                class: "absolute bottom-0 right-0 w-4 h-4 cursor-nwse-resize z-10",
                onPointerdown: M
            }, [...m[1] || (m[1] = [v("svg", {
                width: "16",
                height: "16",
                viewBox: "0 0 16 16",
                class: "text-zinc-500 opacity-60"
            }, [v("path", {
                d: "M14 14L8 14M14 14L14 8M14 14L6 6",
                stroke: "currentColor",
                "stroke-width": "1.5",
                "stroke-linecap": "round",
                fill: "none"
            })], -1)])], 32)], 512), [
                [kn, !t.value]
            ]), yn(v("div", {
                class: "rounded-lg px-2 py-1 bg-zinc-800/80 border border-zinc-600/50 text-[9px] font-mono font-bold text-red-400 tracking-wider uppercase cursor-pointer",
                onClick: I
            }, " RENDER ", 512), [
                [kn, t.value]
            ])], 4))
        }
    },
    nc = {
        class: "relative rounded-lg overflow-hidden border border-zinc-500/30 bg-zinc-900/80 backdrop-blur-sm shadow-lg"
    },
    oc = {
        class: "relative flex justify-center"
    },
    rc = {
        class: "absolute top-1 left-1 px-1.5 py-0.5 rounded bg-black/60 text-[10px] font-mono tabular-nums pointer-events-none flex flex-col gap-0.5"
    },
    sc = {
        class: "text-yellow-400"
    },
    ic = {
        class: "text-emerald-400"
    },
    lc = {
        class: "text-sky-400"
    },
    ac = {
        key: 0,
        class: "absolute top-1 right-1 px-1.5 py-0.5 rounded bg-black/60 text-[10px] font-mono tabular-nums pointer-events-none flex flex-col items-end gap-0.5"
    },
    cc = {
        key: 0,
        class: "text-cyan-400"
    },
    uc = {
        key: 1,
        class: "text-green-400"
    },
    fc = .2,
    dc = {
        __name: "DebugMapPanel",
        props: {
            mapData: {
                type: Object,
                required: !0
            },
            cameraPos: {
                type: Object,
                default: () => ({
                    x: 0,
                    y: 0,
                    z: 0
                })
            },
            cameraRotation: {
                type: Object,
                default: () => ({
                    x: 0,
                    y: 0,
                    z: 0,
                    w: 1
                })
            },
            pendingFrames: {
                type: Number,
                default: 0
            },
            roundTripLatency: {
                type: Number,
                default: null
            },
            receiveLatency: {
                type: Number,
                default: null
            },
            atMoveBound: {
                type: Number,
                default: 0
            },
            atViewBound: {
                type: Number,
                default: 0
            }
        },
        setup(e) {
            const t = e,
                n = ze(() => {
                    const {
                        x: $,
                        y: Z,
                        z: ve,
                        w: U
                    } = t.cameraRotation, L = 2 * (U * $ + Z * ve), D = 1 - 2 * ($ * $ + Z * Z), Q = Math.atan2(L, D) * (180 / Math.PI), pe = 2 * (U * Z - ve * $), me = Math.abs(pe) >= 1 ? Math.sign(pe) * 90 : Math.asin(pe) * (180 / Math.PI), ne = 2 * (U * ve + $ * Z), Pe = 1 - 2 * (Z * Z + ve * ve), ge = Math.atan2(ne, Pe) * (180 / Math.PI);
                    return {
                        x: Q,
                        y: me,
                        z: ge
                    }
                }),
                o = V(!1),
                r = V(null),
                s = V(null),
                i = V(!1),
                l = V(null),
                a = V(null);
            let f = {
                    x: 0,
                    y: 0
                },
                u = {
                    x: 0,
                    y: 0
                };
            const p = V(null),
                g = V(!1);
            let _ = {
                    x: 0,
                    y: 0
                },
                B = 0;

            function M($) {
                $.button === 0 && ($.preventDefault(), $.stopPropagation(), i.value = !0, f = {
                    x: $.clientX,
                    y: $.clientY
                }, u = {
                    x: l.value,
                    y: a.value
                }, window.addEventListener("pointermove", q), window.addEventListener("pointerup", G))
            }

            function q($) {
                i.value && (l.value = u.x + $.clientX - f.x, a.value = u.y + $.clientY - f.y)
            }

            function G() {
                i.value = !1, window.removeEventListener("pointermove", q), window.removeEventListener("pointerup", G)
            }

            function I($) {
                $.button === 0 && ($.preventDefault(), $.stopPropagation(), g.value = !0, _ = {
                    x: $.clientX,
                    y: $.clientY
                }, B = p.value, window.addEventListener("pointermove", R), window.addEventListener("pointerup", m))
            }

            function R($) {
                if (!g.value) return;
                const Z = $.clientX - _.x,
                    ve = $.clientY - _.y,
                    U = (Z + ve) / 2;
                p.value = Math.max(120, Math.min(window.innerWidth * .8, B + U))
            }

            function m() {
                g.value = !1, window.removeEventListener("pointermove", R), window.removeEventListener("pointerup", m)
            }

            function P($) {
                $.stopPropagation(), o.value = !o.value
            }
            let W = null,
                A = null;

            function j() {
                const $ = t.mapData;
                if (!$) return null;
                const Z = window.devicePixelRatio || 1,
                    {
                        map: ve,
                        resolution: U,
                        rows: L,
                        cols: D,
                        initial_pos: Q
                    } = $,
                    pe = p.value || 300,
                    me = Math.floor(pe * Z),
                    ne = Math.max(1, Math.floor(me / D)),
                    Pe = D * ne,
                    ge = L * ne,
                    Ie = Math.floor(L / 2),
                    Se = Math.floor(D / 2),
                    Ee = Math.round(10 * Z),
                    Re = $.lookat;
                let ue = 0,
                    he = 0,
                    je = Pe,
                    c = ge;
                if (Re) {
                    const F = Re.x - Q.x,
                        E = Re.z - Q.z,
                        H = (Se + F / U) * ne + ne / 2,
                        K = (Ie - E / U) * ne + ne / 2;
                    ue = Math.min(ue, H - Ee), he = Math.min(he, K - Ee), je = Math.max(je, H + Ee), c = Math.max(c, K + Ee)
                }
                const d = Math.round(-ue),
                    h = Math.round(-he),
                    b = Math.ceil(je - ue),
                    x = Math.ceil(c - he),
                    k = document.createElement("canvas");
                k.width = b, k.height = x;
                const y = k.getContext("2d");
                y.fillStyle = "#0d1117", y.fillRect(0, 0, b, x), y.fillStyle = "#2d5a3f";
                for (let F = 0; F < L; F++)
                    for (let E = 0; E < D; E++) ve[F][E] === 1 && y.fillRect(E * ne + d, F * ne + h, ne, ne);
                y.fillStyle = "rgba(255, 255, 255, 0.06)";
                for (let F = 0; F <= L; F++) {
                    const E = F * ne + h;
                    y.fillRect(d, E, Pe, 1)
                }
                for (let F = 0; F <= D; F++) {
                    const E = F * ne + d;
                    y.fillRect(E, h, 1, ge)
                }
                const T = Se * ne + ne / 2 + d,
                    S = Ie * ne + ne / 2 + h;
                y.strokeStyle = "rgba(255, 255, 255, 0.25)", y.lineWidth = Z;
                const w = Math.round(5 * Z);
                if (y.beginPath(), y.moveTo(T - w, S), y.lineTo(T + w, S), y.moveTo(T, S - w), y.lineTo(T, S + w), y.stroke(), y.beginPath(), y.arc(T, S, Math.round(3 * Z), 0, 2 * Math.PI), y.strokeStyle = "rgba(255, 255, 255, 0.2)", y.stroke(), Re) {
                    const F = Re.x - Q.x,
                        E = Re.z - Q.z,
                        H = (Se + F / U) * ne + ne / 2 + d,
                        K = (Ie - E / U) * ne + ne / 2 + h;
                    y.save(), y.shadowColor = "#ff4444", y.shadowBlur = Math.round(8 * Z), y.beginPath(), y.arc(H, K, Math.round(4 * Z), 0, 2 * Math.PI), y.fillStyle = "#ff3333", y.fill(), y.restore(), y.beginPath(), y.arc(H, K, Math.round(2 * Z), 0, 2 * Math.PI), y.fillStyle = "#ffffff", y.fill()
                }
                return A = {
                    canvasW: b,
                    canvasH: x,
                    dpr: Z,
                    resolution: U,
                    rows: L,
                    cols: D,
                    centerRow: Ie,
                    centerCol: Se,
                    ox: d,
                    oy: h,
                    CELL_SIZE: ne,
                    initial_pos: Q,
                    cssW: pe
                }, W = k, k
            }

            function C() {
                const $ = s.value;
                if (!$ || !t.mapData) return;
                const Z = window.devicePixelRatio || 1,
                    ve = p.value || 300;
                if ((!W || !A || A.cssW !== ve || A.dpr !== Z || A.rows !== t.mapData.rows || A.cols !== t.mapData.cols) && j(), !W || !A) return;
                const U = A;
                ($.width !== U.canvasW || $.height !== U.canvasH) && ($.width = U.canvasW, $.height = U.canvasH, $.style.width = U.canvasW / U.dpr + "px", $.style.height = U.canvasH / U.dpr + "px");
                const L = $.getContext("2d");
                L.drawImage(W, 0, 0);
                const D = t.cameraPos.x,
                    Q = t.cameraPos.y,
                    pe = t.cameraPos.z;
                if (D !== 0 || Q !== 0 || pe !== 0) {
                    const me = D - U.initial_pos.x,
                        ne = pe - U.initial_pos.z,
                        Pe = (U.centerCol + me / U.resolution) * U.CELL_SIZE + U.CELL_SIZE / 2 + U.ox,
                        ge = (U.centerRow - ne / U.resolution) * U.CELL_SIZE + U.CELL_SIZE / 2 + U.oy,
                        {
                            x: Ie,
                            y: Se,
                            z: Ee,
                            w: Re
                        } = t.cameraRotation,
                        ue = 2 * (Ie * Ee + Re * Se),
                        he = 1 - 2 * (Ie * Ie + Se * Se),
                        je = Math.round(18 * U.dpr),
                        c = Pe + ue * je,
                        d = ge - he * je;
                    L.save(), L.shadowColor = "#44ff88", L.shadowBlur = Math.round(6 * U.dpr), L.beginPath(), L.moveTo(Pe, ge), L.lineTo(c, d), L.strokeStyle = "rgba(80, 255, 130, 0.9)", L.lineWidth = Math.round(2 * U.dpr), L.lineCap = "round", L.stroke();
                    const h = Math.round(5 * U.dpr),
                        b = .45,
                        x = Math.atan2(ue, he);
                    L.beginPath(), L.moveTo(c, d), L.lineTo(c - h * Math.sin(x - b), d + h * Math.cos(x - b)), L.moveTo(c, d), L.lineTo(c - h * Math.sin(x + b), d + h * Math.cos(x + b)), L.stroke(), L.restore(), L.save(), L.shadowColor = "#22ff44", L.shadowBlur = Math.round(8 * U.dpr), L.beginPath(), L.arc(Pe, ge, Math.round(4 * U.dpr), 0, 2 * Math.PI), L.fillStyle = "#44ff77", L.fill(), L.restore(), L.beginPath(), L.arc(Pe, ge, Math.round(2 * U.dpr), 0, 2 * Math.PI), L.fillStyle = "#ffffff", L.fill()
                }
            }
            rt([() => t.mapData, p], () => {
                W = null, A = null, qt(C)
            }, {
                deep: !0
            }), rt([() => t.cameraPos, () => t.cameraRotation], () => {
                qt(C)
            }, {
                deep: !0
            });
            let Y = null;

            function re() {
                W = null, A = null, qt(C), z()
            }

            function z() {
                Y && Y.removeEventListener("change", re);
                const $ = window.devicePixelRatio;
                Y = window.matchMedia(`(resolution: ${$}dppx)`), Y.addEventListener("change", re)
            }
            return at(() => {
                const $ = window.innerWidth * fc;
                p.value = $, l.value = 16, a.value = window.innerHeight - 16, qt(C), requestAnimationFrame(() => {
                    const Z = r.value;
                    if (Z) {
                        const ve = Z.getBoundingClientRect();
                        a.value = window.innerHeight - ve.height - 16
                    }
                }), z()
            }), ct(() => {
                window.removeEventListener("pointermove", q), window.removeEventListener("pointerup", G), window.removeEventListener("pointermove", R), window.removeEventListener("pointerup", m), Y && Y.removeEventListener("change", re)
            }), ($, Z) => (X(), te("div", {
                ref_key: "panelRef",
                ref: r,
                class: "hidden md:block z-50",
                style: kt({
                    position: "fixed",
                    left: l.value !== null ? l.value + "px" : "16px",
                    top: a.value !== null ? a.value + "px" : "auto",
                    width: o.value ? "auto" : p.value !== null ? p.value + "px" : "auto",
                    cursor: i.value ? "grabbing" : "auto",
                    userSelect: "none"
                })
            }, [yn(v("div", nc, [v("div", {
                class: "flex items-center justify-between px-2 py-1 bg-zinc-800/90 cursor-grab active:cursor-grabbing select-none",
                onPointerdown: M
            }, [Z[0] || (Z[0] = v("div", {
                class: "flex items-center gap-1.5"
            }, [v("div", {
                class: "px-1.5 py-0.5 rounded bg-emerald-600/80 text-[9px] font-mono font-bold text-white tracking-wider uppercase"
            }, " MAP ")], -1)), v("div", {
                class: "flex items-center gap-1"
            }, [v("button", {
                class: "w-5 h-5 rounded flex items-center justify-center text-zinc-400 hover:text-white hover:bg-zinc-700 transition-colors text-[10px]",
                onClick: P,
                title: "Collapse"
            }, " — ")])], 32), v("div", oc, [v("canvas", {
                ref_key: "canvasRef",
                ref: s,
                style: {
                    display: "block",
                    imageRendering: "pixelated"
                }
            }, null, 512), v("div", rc, [v("span", sc, "Q: " + Fe(e.pendingFrames), 1), v("span", ic, "P: " + Fe(e.cameraPos.x.toFixed(2)) + ", " + Fe(e.cameraPos.y.toFixed(2)) + ", " + Fe(e.cameraPos.z.toFixed(2)), 1), v("span", lc, "R: " + Fe(n.value.x.toFixed(1)) + ", " + Fe(n.value.y.toFixed(1)) + ", " + Fe(n.value.z.toFixed(1)), 1)]), e.receiveLatency != null || e.roundTripLatency != null ? (X(), te("div", ac, [e.receiveLatency != null ? (X(), te("span", cc, "Recv " + Fe(e.receiveLatency) + "ms", 1)) : $e("", !0), e.roundTripLatency != null ? (X(), te("span", uc, "Show " + Fe(e.roundTripLatency) + "ms", 1)) : $e("", !0)])) : $e("", !0)]), v("div", {
                class: "absolute bottom-0 right-0 w-4 h-4 cursor-nwse-resize z-10",
                onPointerdown: I
            }, [...Z[1] || (Z[1] = [v("svg", {
                width: "16",
                height: "16",
                viewBox: "0 0 16 16",
                class: "text-zinc-500 opacity-60"
            }, [v("path", {
                d: "M14 14L8 14M14 14L14 8M14 14L6 6",
                stroke: "currentColor",
                "stroke-width": "1.5",
                "stroke-linecap": "round",
                fill: "none"
            })], -1)])], 32)], 512), [
                [kn, !o.value]
            ]), yn(v("div", {
                class: "rounded-lg px-2 py-1 bg-zinc-800/80 border border-zinc-600/50 text-[9px] font-mono font-bold text-emerald-400 tracking-wider uppercase cursor-pointer",
                onClick: P
            }, " MAP ", 512), [
                [kn, o.value]
            ])], 4))
        }
    },
    pc = ["width", "height", "viewBox"],
    hc = ["y2"],
    gc = ["y2"],
    vc = {
        class: "font-['Menlo',sans-serif] leading-[10px] text-[10px] tracking-[0.5px] uppercase text-white whitespace-nowrap"
    },
    mc = 360 / 120,
    yc = 360 / 360,
    bc = {
        __name: "FlowStatus",
        props: {
            isFlowing: {
                type: Boolean,
                default: !0
            },
            size: {
                type: Number,
                default: 14
            }
        },
        setup(e) {
            const t = e,
                n = V(null),
                o = V(null),
                r = t.size / 2,
                s = t.size / 2,
                i = t.size / 2 - 1.2,
                l = i * .48,
                a = i * .72;
            let f = 0,
                u = 0,
                p = 0,
                g = 0,
                _ = 0;

            function B() {
                t.isFlowing ? (p += (mc - p) * .03, g += (yc - g) * .03) : (p *= 1 - .03, g *= 1 - .03, Math.abs(p) < .01 && (p = 0), Math.abs(g) < .01 && (g = 0)), f = (f + p) % 360, u = (u + g) % 360, n.value && n.value.setAttribute("transform", `rotate(${u}, ${r}, ${s})`), o.value && o.value.setAttribute("transform", `rotate(${f}, ${r}, ${s})`), _ = requestAnimationFrame(B)
            }
            return at(() => {
                _ = requestAnimationFrame(B)
            }), ct(() => {
                cancelAnimationFrame(_)
            }), (M, q) => (X(), te("div", {
                class: de(["absolute top-[8px] left-[8px] flex items-center gap-[5.996px] pointer-events-none z-20 px-2 py-1.5 rounded-full border transition-[background-color,border-color,backdrop-filter] duration-200", e.isFlowing ? "bg-transparent border-transparent" : "bg-black/30 backdrop-blur-[5px] border-white/10"])
            }, [(X(), te("svg", {
                width: e.size,
                height: e.size,
                viewBox: `0 0 ${e.size} ${e.size}`,
                fill: "none",
                class: "opacity-70 shrink-0"
            }, [v("circle", {
                cx: r,
                cy: s,
                r: i,
                stroke: "currentColor",
                "stroke-width": "1.17",
                "stroke-linecap": "round"
            }), v("line", {
                ref_key: "hourRef",
                ref: n,
                x1: r,
                y1: s,
                x2: r,
                y2: s - l,
                stroke: "currentColor",
                "stroke-width": "1.3",
                "stroke-linecap": "round"
            }, null, 8, hc), v("line", {
                ref_key: "minuteRef",
                ref: o,
                x1: r,
                y1: s,
                x2: r,
                y2: s - a,
                stroke: "currentColor",
                "stroke-width": "1.0",
                "stroke-linecap": "round"
            }, null, 8, gc)], 8, pc)), v("span", vc, Fe(e.isFlowing ? "FLOWING" : "FROZEN"), 1)], 2))
        }
    },
    xc = {
        style: {
            "grid-column": "2",
            "grid-row": "1",
            width: "12px",
            height: "12px"
        }
    },
    wc = {
        class: "block w-full h-full",
        fill: "none",
        viewBox: "0 0 12 12"
    },
    _c = ["stroke", "stroke-opacity"],
    kc = {
        style: {
            "grid-column": "1",
            "grid-row": "2",
            width: "12px",
            height: "12px"
        }
    },
    Sc = {
        class: "block w-full h-full",
        fill: "none",
        viewBox: "0 0 12 12"
    },
    Cc = ["stroke", "stroke-opacity"],
    Tc = {
        style: {
            "grid-column": "2",
            "grid-row": "2",
            width: "12px",
            height: "12px"
        },
        class: "flex items-center justify-center"
    },
    Ec = {
        key: 0,
        class: "block",
        width: "6",
        height: "6",
        fill: "none",
        viewBox: "0 0 6 6"
    },
    Mc = {
        key: 1,
        class: "block w-full h-full",
        fill: "none",
        viewBox: "0 0 12 12"
    },
    Lc = {
        style: {
            "grid-column": "3",
            "grid-row": "2",
            width: "12px",
            height: "12px"
        }
    },
    Pc = {
        class: "block w-full h-full",
        fill: "none",
        viewBox: "0 0 12 12"
    },
    Rc = ["stroke", "stroke-opacity"],
    Ac = {
        style: {
            "grid-column": "2",
            "grid-row": "3",
            width: "12px",
            height: "12px"
        }
    },
    $c = {
        class: "block w-full h-full",
        fill: "none",
        viewBox: "0 0 12 12"
    },
    Dc = ["stroke", "stroke-opacity"],
    Fn = "#FFDD33",
    In = "white",
    Bn = .5,
    qr = {
        __name: "DirectionIndicator",
        props: {
            direction: {
                type: Object,
                default: () => ({
                    up: !1,
                    down: !1,
                    left: !1,
                    right: !1
                })
            },
            side: {
                type: String,
                required: !0,
                validator: e => ["left", "right"].includes(e)
            }
        },
        setup(e) {
            const t = e,
                n = ze(() => t.direction.up ? Fn : In),
                o = ze(() => t.direction.up ? 1 : Bn),
                r = ze(() => t.direction.left ? Fn : In),
                s = ze(() => t.direction.left ? 1 : Bn),
                i = ze(() => t.direction.right ? Fn : In),
                l = ze(() => t.direction.right ? 1 : Bn),
                a = ze(() => t.direction.down ? Fn : In),
                f = ze(() => t.direction.down ? 1 : Bn);
            return (u, p) => (X(), te("div", {
                class: de(["absolute bottom-[8px] grid pointer-events-none z-20", e.side === "left" ? "left-[8px]" : "right-[8px]"]),
                style: {
                    "grid-template-columns": "repeat(3, 12px)",
                    "grid-template-rows": "repeat(3, 12px)"
                }
            }, [v("div", xc, [(X(), te("svg", wc, [v("path", {
                d: "M9 7.5L6 4.5L3 7.5",
                stroke: n.value,
                "stroke-linecap": "round",
                "stroke-linejoin": "round",
                "stroke-opacity": o.value,
                "stroke-width": "1.33333"
            }, null, 8, _c)]))]), v("div", kc, [(X(), te("svg", Sc, [v("path", {
                d: "M7.5 9L4.5 6L7.5 3",
                stroke: r.value,
                "stroke-linecap": "round",
                "stroke-linejoin": "round",
                "stroke-opacity": s.value,
                "stroke-width": "1.33333"
            }, null, 8, Cc)]))]), v("div", Tc, [e.side === "left" ? (X(), te("svg", Ec, [...p[0] || (p[0] = [v("circle", {
                cx: "3",
                cy: "3",
                r: "3",
                fill: "white"
            }, null, -1)])])) : (X(), te("svg", Mc, [...p[1] || (p[1] = [v("path", {
                d: "M1 6C1 6 3 2 6 2C9 2 11 6 11 6C11 6 9 10 6 10C3 10 1 6 1 6Z",
                stroke: "white",
                "stroke-linecap": "round",
                "stroke-linejoin": "round"
            }, null, -1), v("circle", {
                cx: "6",
                cy: "6",
                r: "1.5",
                stroke: "white",
                "stroke-linecap": "round",
                "stroke-linejoin": "round"
            }, null, -1)])]))]), v("div", Lc, [(X(), te("svg", Pc, [v("path", {
                d: "M4.5 9L7.5 6L4.5 3",
                stroke: i.value,
                "stroke-linecap": "round",
                "stroke-linejoin": "round",
                "stroke-opacity": l.value,
                "stroke-width": "1.33333"
            }, null, 8, Rc)]))]), v("div", Ac, [(X(), te("svg", $c, [v("path", {
                d: "M3 4.5L6 7.5L9 4.5",
                stroke: a.value,
                "stroke-linecap": "round",
                "stroke-linejoin": "round",
                "stroke-opacity": f.value,
                "stroke-width": "1.33333"
            }, null, 8, Dc)]))])], 2))
        }
    },
    Oc = (e, t) => {
        const n = e.__vccOpts || e;
        for (const [o, r] of t) n[o] = r;
        return n
    },
    zc = ["src"],
    Fc = {
        key: 1,
        class: "absolute inset-0 flex flex-col items-center justify-center bg-zinc-950 z-40"
    },
    Ic = {
        key: 2,
        class: "absolute inset-0 flex flex-col items-center justify-center bg-zinc-950 z-40"
    },
    Bc = {
        class: "text-center space-y-8 px-4"
    },
    Nc = {
        class: "space-y-4"
    },
    jc = {
        class: "font-['Press_Start_2P'] text-red-500 text-[16px] sm:text-[24px] tracking-wider drop-shadow-[0_0_10px_rgba(239,68,68,0.8)] leading-relaxed"
    },
    Uc = {
        class: "font-['Press_Start_2P'] text-zinc-400 text-[10px] sm:text-[12px] tracking-wider gameover-blink leading-relaxed"
    },
    Hc = {
        key: 4,
        class: "absolute bottom-5 left-5 gap-x-1 gap-y-1 grid-cols-[repeat(3,fit-content(100%))] grid-rows-[repeat(2,fit-content(100%))] inline-grid pointer-events-none z-20"
    },
    Wc = {
        key: 5,
        class: "absolute bottom-5 right-5 gap-x-1 gap-y-1 grid-cols-[repeat(3,fit-content(100%))] grid-rows-[repeat(2,fit-content(100%))] inline-grid pointer-events-none z-20"
    },
    Vc = {
        class: "col-start-2 row-start-1"
    },
    Kc = {
        class: "col-start-1 row-start-2"
    },
    qc = {
        width: "16",
        height: "16",
        viewBox: "0 0 16 16",
        fill: "none",
        style: {
            transform: "rotate(-90deg)"
        }
    },
    Gc = {
        class: "col-start-2 row-start-2"
    },
    Yc = {
        width: "16",
        height: "16",
        viewBox: "0 0 16 16",
        fill: "none",
        style: {
            transform: "rotate(180deg)"
        }
    },
    Xc = {
        class: "col-start-3 row-start-2"
    },
    Jc = {
        width: "16",
        height: "16",
        viewBox: "0 0 16 16",
        fill: "none",
        style: {
            transform: "rotate(90deg)"
        }
    },
    Zc = {
        key: 7,
        class: "absolute top-3 right-3 px-2 py-0.5 rounded bg-black/60 text-white text-[11px] font-mono z-20 pointer-events-none"
    },
    Co = 200,
    Qc = 400,
    eu = {
        __name: "PreviewPanel",
        props: {
            loading: {
                type: Boolean,
                default: !0
            },
            loadingText: {
                type: String,
                default: ""
            },
            frameSrc: {
                type: String,
                default: ""
            },
            isKeyboardMode: {
                type: Boolean,
                default: !1
            },
            keyStates: {
                type: Object,
                default: () => ({
                    moveForward: 0,
                    moveBackward: 0,
                    moveLeft: 0,
                    moveRight: 0,
                    lookUp: 0,
                    lookDown: 0,
                    lookLeft: 0,
                    lookRight: 0
                })
            },
            connectionState: {
                type: String,
                default: "loading"
            },
            isGameOver: {
                type: Boolean,
                default: !1
            },
            errorType: {
                type: String,
                default: ""
            },
            isInQueue: {
                type: Boolean,
                default: !1
            },
            renderFrameSrc: {
                type: String,
                default: ""
            },
            renderPipEnabled: {
                type: Boolean,
                default: !1
            },
            debugPipEnabled: {
                type: Boolean,
                default: !1
            },
            mapData: {
                type: Object,
                default: null
            },
            roundTripLatency: {
                type: Number,
                default: null
            },
            receiveLatency: {
                type: Number,
                default: null
            },
            pendingFrames: {
                type: Number,
                default: 0
            },
            cameraPos: {
                type: Object,
                default: () => ({
                    x: 0,
                    y: 0,
                    z: 0
                })
            },
            cameraRotation: {
                type: Object,
                default: () => ({
                    x: 0,
                    y: 0,
                    z: 0,
                    w: 1
                })
            },
            atMoveBound: {
                type: Number,
                default: 0
            },
            atViewBound: {
                type: Number,
                default: 0
            },
            frameIndex: {
                type: Number,
                default: -1
            },
            leftDir: {
                type: Object,
                default: () => ({
                    up: !1,
                    down: !1,
                    left: !1,
                    right: !1
                })
            },
            rightDir: {
                type: Object,
                default: () => ({
                    up: !1,
                    down: !1,
                    left: !1,
                    right: !1
                })
            }
        },
        emits: ["dragStart", "dragEnd", "dragLook"],
        setup(e, {
            emit: t
        }) {
            const n = e,
                o = t,
                r = V("hidden");
            let s = 0,
                i = null;

            function l() {
                s = Date.now(), (r.value === "hidden" || r.value === "fadeout") && (r.value = "appear", setTimeout(() => {
                    r.value === "appear" && (r.value = "hold")
                }, 150)), i && clearTimeout(i), i = setTimeout(() => {
                    a()
                }, Co)
            }
            rt(() => n.atMoveBound, m => {
                m > 0 && l()
            }), rt(() => n.atViewBound, m => {
                m > 0 && l()
            });

            function a() {
                const m = Date.now() - s;
                if (m < Co) {
                    i = setTimeout(a, Co - m);
                    return
                }(r.value === "hold" || r.value === "appear") && (r.value = "fadeout", i = setTimeout(() => {
                    r.value === "fadeout" && (r.value = "hidden"), i = null
                }, Qc))
            }
            const f = ze(() => {
                    const m = n.connectionState === "error" && !n.isGameOver;
                    return console.log("[PreviewPanel] showErrorOverlay computed:", {
                        connectionState: n.connectionState,
                        isGameOver: n.isGameOver,
                        result: m
                    }), m
                }),
                u = ze(() => {
                    const m = n.loading && n.connectionState !== "error" && !n.isGameOver;
                    return console.log("[PreviewPanel] showLoadingOverlay computed:", {
                        loading: n.loading,
                        connectionState: n.connectionState,
                        isGameOver: n.isGameOver,
                        result: m
                    }), m
                }),
                p = ze(() => {
                    const m = n.mapData;
                    if (!m) return !1;
                    if (m.repeat > 0 && n.frameIndex > m.repeat) return !0;
                    if (m.pause && m.pause.length > 0) {
                        for (const [P, W] of m.pause)
                            if (n.frameIndex >= P && n.frameIndex <= W) return !0
                    }
                    return !1
                });
            rt([() => n.connectionState, () => n.errorType, () => n.loading], ([m, P, W]) => {
                console.log("[PreviewPanel] State changed:", {
                    connectionState: m,
                    errorType: P,
                    loading: W,
                    showErrorOverlay: f.value,
                    showLoadingOverlay: u.value
                })
            });
            let g = !1,
                _ = null,
                B = 0,
                M = 0;

            function q(m) {
                if (!(typeof m.button == "number" && m.button !== 0)) {
                    m.preventDefault(), g = !0, _ = m.pointerId;
                    try {
                        m.currentTarget.setPointerCapture(_)
                    } catch {}
                    B = m.clientX, M = m.clientY, o("dragStart")
                }
            }

            function G(m) {
                if (!g || m.pointerId !== _) return;
                const P = m.clientX - B,
                    W = m.clientY - M;
                B = m.clientX, M = m.clientY, o("dragLook", {
                    dx: -P,
                    dy: -W
                })
            }

            function I(m) {
                m.pointerId === _ && R()
            }

            function R() {
                g && (g = !1, _ = null, o("dragEnd"))
            }
            return (m, P) => (X(), te("div", {
                class: "w-full max-h-full aspect-square sm:aspect-[4/3] relative overflow-hidden shadow-inner bg-zinc-950 rounded-[20px] sm:rounded-[32px]",
                onPointerdown: q,
                onPointermove: G,
                onPointerup: I,
                onPointercancel: I,
                onLostpointercapture: R,
                onDragstart: P[3] || (P[3] = Ke(() => {}, ["prevent"]))
            }, [yn(v("img", {
                src: e.frameSrc,
                alt: "",
                draggable: "false",
                class: "absolute inset-0 w-full h-full sm:object-contain object-cover block select-none",
                style: {
                    "-webkit-user-drag": "none"
                },
                onDragstart: P[0] || (P[0] = Ke(() => {}, ["prevent"]))
            }, null, 40, zc), [
                [kn, e.frameSrc]
            ]), P[10] || (P[10] = v("div", {
                class: "absolute inset-0 pointer-events-none bg-gradient-to-t from-black/50 via-transparent to-black/20"
            }, null, -1)), P[11] || (P[11] = v("div", {
                class: "absolute inset-0 pointer-events-none shadow-[inset_0_0_80px_rgba(0,0,0,0.3)]"
            }, null, -1)), r.value !== "hidden" ? (X(), te("div", {
                key: 0,
                class: de(["absolute inset-0 pointer-events-none z-10", {
                    "move-bound-appear": r.value === "appear",
                    "move-bound-hold": r.value === "hold",
                    "move-bound-fadeout": r.value === "fadeout"
                }]),
                style: {
                    background: "radial-gradient(circle at center, transparent 0%, transparent 50%, rgba(59, 130, 246, 0.3) 70%, rgba(59, 130, 246, 0.70) 100%)"
                }
            }, null, 2)) : $e("", !0), e.isGameOver ? (X(), te("div", Fc, [...P[4] || (P[4] = [Fo('<div class="text-center space-y-8 px-4" data-v-9f694a94><div class="space-y-4" data-v-9f694a94><div class="font-[&#39;Press_Start_2P&#39;] text-red-500 text-[20px] sm:text-[28px] tracking-wider drop-shadow-[0_0_10px_rgba(239,68,68,0.8)]" data-v-9f694a94> TIME&#39;S UP </div><div class="font-[&#39;Press_Start_2P&#39;] text-zinc-400 text-[10px] sm:text-[12px] tracking-wider gameover-blink" data-v-9f694a94> PRESS START TO CONTINUE </div></div><div class="absolute inset-0 pointer-events-none bg-[repeating-linear-gradient(0deg,transparent,transparent_2px,rgba(0,0,0,0.1)_2px,rgba(0,0,0,0.1)_4px)] opacity-30" data-v-9f694a94></div></div>', 1)])])) : $e("", !0), f.value ? (X(), te("div", Ic, [v("div", Bc, [v("div", Nc, [v("div", jc, Fe(e.errorType === "high_demand" ? "HIGH DEMAND" : e.errorType === "queue_timeout" ? "QUEUE TIMEOUT" : e.errorType === "server" ? "SERVER ERROR" : "CONNECTION ERROR"), 1), v("div", Uc, Fe(e.errorType === "high_demand" || e.errorType === "queue_timeout" ? "PLEASE TRY AGAIN LATER" : "PRESS START TO RETRY"), 1)]), P[5] || (P[5] = v("div", {
                class: "absolute inset-0 pointer-events-none bg-[repeating-linear-gradient(0deg,transparent,transparent_2px,rgba(0,0,0,0.1)_2px,rgba(0,0,0,0.1)_4px)] opacity-30"
            }, null, -1))])])) : $e("", !0), u.value ? (X(), Zt(Ga, {
                key: 3,
                text: e.loadingText,
                "is-in-queue": e.isInQueue
            }, null, 8, ["text", "is-in-queue"])) : $e("", !0), e.isKeyboardMode && !e.loading ? (X(), te("div", Hc, [v("div", {
                class: de(["kbd-key", {
                    pressed: e.keyStates.moveLeft
                }]),
                style: {
                    "grid-column": "1",
                    "grid-row": "2"
                }
            }, "A", 2), v("div", {
                class: de(["kbd-key", {
                    pressed: e.keyStates.moveBackward
                }]),
                style: {
                    "grid-column": "2",
                    "grid-row": "2"
                }
            }, "S", 2), v("div", {
                class: de(["kbd-key", {
                    pressed: e.keyStates.moveForward
                }]),
                style: {
                    "grid-column": "2",
                    "grid-row": "1"
                }
            }, "W", 2), v("div", {
                class: de(["kbd-key", {
                    pressed: e.keyStates.moveRight
                }]),
                style: {
                    "grid-column": "3",
                    "grid-row": "2"
                }
            }, "D", 2)])) : $e("", !0), e.isKeyboardMode && !e.loading ? (X(), te("div", Wc, [v("div", Vc, [v("div", {
                class: de(["kbd-arrow", {
                    pressed: e.keyStates.lookUp
                }])
            }, [...P[6] || (P[6] = [v("svg", {
                width: "16",
                height: "16",
                viewBox: "0 0 16 16",
                fill: "none"
            }, [v("path", {
                d: "M3.33333 8L8 3.33333M8 3.33333L12.6667 8M8 3.33333V12.6667",
                stroke: "white",
                "stroke-linecap": "round",
                "stroke-linejoin": "round"
            })], -1)])], 2)]), v("div", Kc, [v("div", {
                class: de(["kbd-arrow", {
                    pressed: e.keyStates.lookLeft
                }])
            }, [(X(), te("svg", qc, [...P[7] || (P[7] = [v("path", {
                d: "M3.33333 8L8 3.33333M8 3.33333L12.6667 8M8 3.33333V12.6667",
                stroke: "white",
                "stroke-linecap": "round",
                "stroke-linejoin": "round"
            }, null, -1)])]))], 2)]), v("div", Gc, [v("div", {
                class: de(["kbd-arrow", {
                    pressed: e.keyStates.lookDown
                }])
            }, [(X(), te("svg", Yc, [...P[8] || (P[8] = [v("path", {
                d: "M3.33333 8L8 3.33333M8 3.33333L12.6667 8M8 3.33333V12.6667",
                stroke: "white",
                "stroke-linecap": "round",
                "stroke-linejoin": "round"
            }, null, -1)])]))], 2)]), v("div", Xc, [v("div", {
                class: de(["kbd-arrow", {
                    pressed: e.keyStates.lookRight
                }])
            }, [(X(), te("svg", Jc, [...P[9] || (P[9] = [v("path", {
                d: "M3.33333 8L8 3.33333M8 3.33333L12.6667 8M8 3.33333V12.6667",
                stroke: "white",
                "stroke-linecap": "round",
                "stroke-linejoin": "round"
            }, null, -1)])]))], 2)])])) : $e("", !0), !e.isKeyboardMode && !e.loading ? (X(), te(Qe, {
                key: 6
            }, [Le(qr, {
                direction: e.leftDir,
                side: "left"
            }, null, 8, ["direction"]), Le(qr, {
                direction: e.rightDir,
                side: "right"
            }, null, 8, ["direction"])], 64)) : $e("", !0), Le(bc, {
                "is-flowing": !p.value
            }, null, 8, ["is-flowing"]), e.renderPipEnabled && e.frameIndex >= 0 ? (X(), te("div", Zc, " F" + Fe(e.frameIndex), 1)) : $e("", !0), e.renderPipEnabled ? (X(), Zt(tc, {
                key: 8,
                "frame-src": e.renderFrameSrc,
                "frame-index": e.frameIndex,
                onPointerdown: P[1] || (P[1] = Ke(() => {}, ["stop"]))
            }, null, 8, ["frame-src", "frame-index"])) : $e("", !0), e.debugPipEnabled && e.mapData ? (X(), Zt(dc, {
                key: 9,
                "map-data": e.mapData,
                "camera-pos": e.cameraPos,
                "camera-rotation": e.cameraRotation,
                "pending-frames": e.pendingFrames,
                "round-trip-latency": e.roundTripLatency,
                "receive-latency": e.receiveLatency,
                "at-move-bound": e.atMoveBound,
                "at-view-bound": e.atViewBound,
                onPointerdown: P[2] || (P[2] = Ke(() => {}, ["stop"]))
            }, null, 8, ["map-data", "camera-pos", "camera-rotation", "pending-frames", "round-trip-latency", "receive-latency", "at-move-bound", "at-view-bound"])) : $e("", !0)], 32))
        }
    },
    tu = Oc(eu, [
        ["__scopeId", "data-v-9f694a94"]
    ]),
    nu = {
        key: 0,
        class: "absolute inset-0 rounded-full bg-[radial-gradient(circle_at_50%_50%,rgba(100,116,139,0.3),transparent)] opacity-60"
    },
    Gr = {
        __name: "Joystick",
        props: {
            externalX: {
                type: Number,
                default: 0
            },
            externalY: {
                type: Number,
                default: 0
            },
            isDarkMode: {
                type: Boolean,
                default: !0
            }
        },
        emits: ["update:value", "activeChange"],
        setup(e, {
            emit: t
        }) {
            const n = e,
                o = t,
                r = V(null),
                s = V(null),
                i = V(!1),
                l = V(0),
                a = V(0),
                f = V(20);
            let u = null,
                p = null,
                g = null;

            function _() {
                if (!r.value || !s.value) return;
                const W = r.value.getBoundingClientRect(),
                    A = s.value.getBoundingClientRect(),
                    j = W.width / 2,
                    C = A.width / 2;
                f.value = Math.max(0, j - C)
            }
            at(() => {
                _(), g = new ResizeObserver(_), r.value && g.observe(r.value)
            }), ct(() => {
                g == null || g.disconnect()
            });
            const B = ze(() => i.value ? l.value : n.externalX),
                M = ze(() => i.value ? a.value : n.externalY),
                q = ze(() => {
                    const W = Math.max(-1, Math.min(1, B.value)),
                        A = Math.max(-1, Math.min(1, M.value));
                    return {
                        transform: `translate(${W*f.value}px, ${A*f.value}px)`,
                        transition: i.value ? "none" : "transform 0.15s ease-out",
                        touchAction: "none"
                    }
                });

            function G(W) {
                i.value = !0, u = W.pointerId, p = r.value.getBoundingClientRect(), r.value.setPointerCapture(u), o("activeChange", !0), P(W)
            }

            function I(W) {
                !i.value || W.pointerId !== u || P(W)
            }

            function R(W) {
                W.pointerId === u && m()
            }

            function m() {
                i.value && (i.value = !1, u = null, l.value = 0, a.value = 0, o("update:value", {
                    x: 0,
                    y: 0
                }), o("activeChange", !1))
            }

            function P(W) {
                if (!p) return;
                const A = p.left + p.width / 2,
                    j = p.top + p.height / 2;
                let C = W.clientX - A,
                    Y = W.clientY - j;
                const re = Math.sqrt(C * C + Y * Y);
                re > f.value && (C = C / re * f.value, Y = Y / re * f.value);
                const z = f.value > 0 ? C / f.value : 0,
                    $ = f.value > 0 ? Y / f.value : 0;
                l.value = Math.max(-1, Math.min(1, z)), a.value = Math.max(-1, Math.min(1, $)), o("update:value", {
                    x: l.value,
                    y: a.value
                })
            }
            return (W, A) => (X(), te("div", {
                ref_key: "containerRef",
                ref: r,
                class: de(["relative w-32 h-32 sm:w-28 sm:h-28 lg:w-32 lg:h-32 rounded-full flex items-center justify-center border transition-colors duration-500 ease-in-out", e.isDarkMode ? "bg-zinc-700/40 border-zinc-500/60 shadow-[inset_0_2px_8px_rgba(0,0,0,0.4)]" : "bg-zinc-50/50 border-zinc-100 shadow-[inset_0_1px_4px_rgba(0,0,0,0.05)]"]),
                onPointerdown: G,
                onPointermove: I,
                onPointerup: R,
                onPointercancel: R,
                onLostpointercapture: m
            }, [v("div", {
                ref_key: "knobRef",
                ref: s,
                class: de(["w-22 h-22 rounded-full flex items-center justify-center overflow-hidden cursor-grab active:cursor-grabbing z-20 relative", e.isDarkMode ? "bg-gradient-to-br from-zinc-600 to-zinc-900 shadow-[0_4px_16px_rgba(0,0,0,0.6),0_0_0_1px_rgba(255,255,255,0.1)]" : "bg-zinc-900 shadow-xl"]),
                style: kt(q.value)
            }, [v("div", {
                class: de(["w-full h-full bg-gradient-to-br opacity-80", e.isDarkMode ? "from-zinc-500 to-zinc-800" : "from-zinc-700 to-zinc-950"])
            }, null, 2), e.isDarkMode ? (X(), te("div", nu)) : $e("", !0)], 6), v("div", {
                class: de(["absolute w-[4.5rem] h-[4.5rem] lg:w-[5.5rem] lg:h-[5.5rem] rounded-full border pointer-events-none", e.isDarkMode ? "border-zinc-400/20" : "border-zinc-500/10"])
            }, null, 2)], 34))
        }
    },
    ou = {
        class: "flex items-center justify-between gap-2"
    },
    ru = {
        class: "relative flex-1 overflow-hidden"
    },
    su = ["data-scene-id", "onClick"],
    iu = ["src", "alt"],
    lu = {
        __name: "SceneSidebar",
        props: {
            scenes: {
                type: Array,
                default: () => []
            },
            currentScene: {
                type: String,
                default: null
            },
            isDarkMode: {
                type: Boolean,
                default: !0
            }
        },
        emits: ["select"],
        setup(e, {
            emit: t
        }) {
            const n = e,
                o = t,
                r = V(null),
                s = V(!1),
                i = V(!1);
            let l = !1,
                a = 0,
                f = 0,
                u = !1,
                p = null;

            function g() {
                if (r.value) {
                    const {
                        scrollLeft: A,
                        scrollWidth: j,
                        clientWidth: C
                    } = r.value;
                    s.value = A > 0, i.value = A < j - C - 1
                }
            }

            function _() {
                if (r.value) {
                    const A = r.value.clientWidth * .8;
                    r.value.scrollBy({
                        left: -A,
                        behavior: "smooth"
                    })
                }
            }

            function B() {
                if (r.value) {
                    const A = r.value.clientWidth * .8;
                    r.value.scrollBy({
                        left: A,
                        behavior: "smooth"
                    })
                }
            }

            function M(A) {
                A.button === 0 && (l = !0, u = !1, a = A.clientX, f = r.value.scrollLeft)
            }

            function q(A) {
                if (!l) return;
                const j = A.clientX - a;
                Math.abs(j) > 3 && (u = !0), r.value.scrollLeft = f - j
            }

            function G() {
                l = !1
            }

            function I(A) {
                A.stopPropagation(), A.preventDefault();
                const j = A.changedTouches[0];
                p = j.identifier, l = !0, u = !1, a = j.clientX, f = r.value.scrollLeft
            }

            function R(A) {
                if (!l) return;
                A.stopPropagation();
                const j = Array.from(A.changedTouches).find(Y => Y.identifier === p);
                if (!j) return;
                const C = j.clientX - a;
                Math.abs(C) > 3 && (u = !0), r.value.scrollLeft = f - C
            }

            function m(A) {
                if (A.stopPropagation(), !u && A.target.closest("[data-scene-id]")) {
                    const j = A.target.closest("[data-scene-id]").getAttribute("data-scene-id");
                    o("select", j)
                }
                l = !1, p = null
            }

            function P(A) {
                u || o("select", A)
            }

            function W(A) {
                const j = r.value;
                !j || j.scrollWidth <= j.clientWidth || (A.preventDefault(), j.scrollLeft += A.deltaY || A.deltaX)
            }
            return rt(() => n.scenes, () => {
                setTimeout(g, 50)
            }), at(() => {
                var A, j, C, Y, re;
                g(), (A = r.value) == null || A.addEventListener("scroll", g), (j = r.value) == null || j.addEventListener("wheel", W, {
                    passive: !1
                }), (C = r.value) == null || C.addEventListener("touchstart", I, {
                    passive: !1
                }), (Y = r.value) == null || Y.addEventListener("touchmove", R, {
                    passive: !0
                }), (re = r.value) == null || re.addEventListener("touchend", m, {
                    passive: !0
                }), window.addEventListener("resize", g), window.addEventListener("pointerup", G)
            }), ct(() => {
                var A, j, C, Y, re;
                (A = r.value) == null || A.removeEventListener("scroll", g), (j = r.value) == null || j.removeEventListener("wheel", W), (C = r.value) == null || C.removeEventListener("touchstart", I), (Y = r.value) == null || Y.removeEventListener("touchmove", R), (re = r.value) == null || re.removeEventListener("touchend", m), window.removeEventListener("resize", g), window.removeEventListener("pointerup", G)
            }), (A, j) => (X(), te("div", {
                class: de(["relative border rounded-2xl overflow-hidden transition-colors duration-500 ease-in-out group p-[12px] min-h-[98px]", e.isDarkMode ? "bg-zinc-900/40 border-zinc-700/50" : "bg-white/50 border-zinc-100"])
            }, [v("div", ou, [v("button", {
                class: "relative z-20 hidden md:block text-zinc-400 hover:text-zinc-200 opacity-0 group-hover:opacity-100 transition-opacity duration-300 shrink-0",
                onClick: _
            }, [...j[1] || (j[1] = [v("svg", {
                width: "20",
                height: "20",
                viewBox: "0 0 24 24",
                fill: "none",
                stroke: "currentColor",
                "stroke-width": "1.5",
                "stroke-linecap": "round",
                "stroke-linejoin": "round"
            }, [v("path", {
                d: "m15 18-6-6 6-6"
            })], -1)])]), v("div", ru, [s.value ? (X(), te("div", {
                key: 0,
                class: de(["absolute left-0 top-0 bottom-0 w-12 z-10 pointer-events-none bg-gradient-to-r transition-all duration-500 ease-in-out", e.isDarkMode ? "from-zinc-900/40 via-zinc-900/30 to-transparent" : "from-white/50 via-white/35 to-transparent"])
            }, null, 2)) : $e("", !0), i.value ? (X(), te("div", {
                key: 1,
                class: de(["absolute right-0 top-0 bottom-0 w-12 z-10 pointer-events-none bg-gradient-to-l transition-all duration-500 ease-in-out", e.isDarkMode ? "from-zinc-900/40 via-zinc-900/30 to-transparent" : "from-white/50 via-white/35 to-transparent"])
            }, null, 2)) : $e("", !0), v("div", {
                ref_key: "scrollContainerRef",
                ref: r,
                class: "flex gap-3 overflow-x-auto no-scrollbar py-1 px-4 h-[74px]",
                style: {
                    "touch-action": "pan-x"
                },
                onPointerdown: M,
                onPointermove: q
            }, [(X(!0), te(Qe, null, Fs(e.scenes, C => (X(), te("div", {
                key: C.id,
                "data-scene-id": C.id,
                class: de(["relative flex-shrink-0 w-16 h-16 rounded-xl overflow-hidden cursor-pointer border-2 transition-all", C.id === e.currentScene ? "border-blue-400/50 scale-105" : "border-transparent opacity-70 hover:opacity-100"]),
                onClick: Y => P(C.id)
            }, [v("img", {
                src: C.thumbnail,
                alt: C.name,
                class: "w-full h-full object-cover",
                loading: "lazy",
                draggable: "false",
                onDragstart: j[0] || (j[0] = Ke(() => {}, ["prevent"]))
            }, null, 40, iu)], 10, su))), 128))], 544)]), v("button", {
                class: "relative z-20 hidden md:block text-zinc-400 hover:text-zinc-200 opacity-0 group-hover:opacity-100 transition-opacity shrink-0",
                onClick: B
            }, [...j[2] || (j[2] = [v("svg", {
                width: "20",
                height: "20",
                viewBox: "0 0 24 24",
                fill: "none",
                stroke: "currentColor",
                "stroke-width": "1.5",
                "stroke-linecap": "round",
                "stroke-linejoin": "round"
            }, [v("path", {
                d: "m9 18 6-6-6-6"
            })], -1)])])])], 2))
        }
    },
    au = {
        class: "relative flex justify-between items-center p-2"
    },
    cu = {
        class: "text-zinc-500 text-[10px] font-mono w-[36px] text-right"
    },
    uu = {
        __name: "StatusRow",
        props: {
            connectionState: {
                type: String,
                default: "loading"
            },
            loadingText: {
                type: String,
                default: ""
            },
            isGameOver: {
                type: Boolean,
                default: !1
            },
            firstFrameReceived: {
                type: Boolean,
                default: !1
            }
        },
        emits: ["timeout"],
        setup(e, {
            emit: t
        }) {
            const n = e,
                o = t,
                r = new URLSearchParams(location.search).get("warmup") === "1" ? 600 : 60,
                s = V(f(r));
            let i = null,
                l = null,
                a = !1;

            function f(M) {
                const q = Math.floor(M / 60),
                    G = (M % 60).toString().padStart(2, "0");
                return `${q}:${G}`
            }

            function u() {
                g(), s.value = f(r), a = !1, l = null, console.log("[StatusRow] Timer reset")
            }

            function p() {
                a || i || (a = !0, l = Date.now(), console.log("[StatusRow] Timer started after first frame received"), i = setInterval(() => {
                    const M = Math.floor((Date.now() - l) / 1e3),
                        q = Math.max(0, r - M);
                    if (window.filmRoutes?.size && new URLSearchParams(location.search).get('mode') !== 'free') {
                        s.value = f(M);
                    } else {
                        s.value = f(q), q <= 0 && (clearInterval(i), i = null, o("timeout"))
                    }
                }, 100))
            }

            function g() {
                i && (clearInterval(i), i = null), a = !1, l = null
            }
            rt(() => n.firstFrameReceived, M => {
                M && !a && p()
            }), rt(() => n.connectionState, M => {
                (M === "error" || M === "complete") && g()
            }), at(() => {
                u(), n.firstFrameReceived && p()
            }), ct(() => {
                g()
            });
            const _ = {
                complete: { text: "Complete", color: "#34C759", dotColor: "#34C759" },
                connected: {
                    text: "Power",
                    color: "#34C759",
                    dotColor: "#34C759"
                },
                loading: {
                    text: "Loading",
                    color: "#FCD34D",
                    dotColor: "#FCD34D"
                },
                error: {
                    text: "Power",
                    color: "#EF4444",
                    dotColor: "#EF4444"
                },
                gameover: {
                    text: "Power",
                    color: "#EF4444",
                    dotColor: "#EF4444"
                }
            };

            function B() {
                return n.isGameOver ? _.gameover : _[n.connectionState] || _.loading
            }
            return (M, q) => (X(), te("div", au, [v("div", {
                class: "flex items-center gap-2 text-[10px] font-mono tracking-wider uppercase",
                style: kt({
                    color: B().color
                })
            }, [v("div", {
                class: "w-1.5 h-1.5 rounded-full animate-pulse",
                style: kt({
                    backgroundColor: B().dotColor
                })
            }, null, 4), oi(" " + Fe(B().text), 1)], 4), v("div", cu, Fe(s.value), 1)]))
        }
    },
    fu = {
        class: "flex items-center justify-between px-4 py-2 gap-4"
    },
    du = {
        class: "flex items-center gap-2 flex-1"
    },
    pu = {
        __name: "NoticeBanner",
        props: {
            isDarkMode: {
                type: Boolean,
                default: !1
            }
        },
        emits: ["close"],
        setup(e, {
            emit: t
        }) {
            const n = t;
            return (o, r) => (X(), te("div", {
                class: de(["w-full border-b overflow-hidden", e.isDarkMode ? "bg-zinc-800/50 border-zinc-700/30" : "bg-zinc-100/50 border-zinc-300/30"])
            }, [v("div", fu, [v("div", du, [(X(), te("svg", {
                width: "14",
                height: "14",
                viewBox: "0 0 24 24",
                fill: "none",
                stroke: "currentColor",
                "stroke-width": "2",
                "stroke-linecap": "round",
                "stroke-linejoin": "round",
                class: de(["shrink-0", e.isDarkMode ? "text-zinc-400" : "text-zinc-500"])
            }, [...r[2] || (r[2] = [v("circle", {
                cx: "12",
                cy: "12",
                r: "10"
            }, null, -1), v("path", {
                d: "M12 16v-4"
            }, null, -1), v("path", {
                d: "M12 8h.01"
            }, null, -1)])], 2)), v("span", {
                class: de(["text-[11px] font-mono", e.isDarkMode ? "text-zinc-300" : "text-zinc-600"])
            }, " 若使用代理访问，可能导致高延迟，请关闭后重试 ", 2)]), v("button", {
                class: de(["shrink-0 p-1 rounded-full transition-colors hover:bg-black/10", e.isDarkMode ? "text-zinc-400 hover:text-zinc-200" : "text-zinc-500 hover:text-zinc-700"]),
                "aria-label": "关闭提示",
                onClick: r[0] || (r[0] = s => n("close")),
                onTouchend: r[1] || (r[1] = Ke(s => n("close"), ["stop", "prevent"]))
            }, [...r[3] || (r[3] = [v("svg", {
                width: "14",
                height: "14",
                viewBox: "0 0 14 14",
                fill: "none"
            }, [v("path", {
                d: "M3.5 3.5L10.5 10.5M10.5 3.5L3.5 10.5",
                stroke: "currentColor",
                "stroke-width": "1.5",
                "stroke-linecap": "round"
            })], -1)])], 34)])], 2))
        }
    };

function hu() {
    return location.origin
}

function gu() {
    return `${location.protocol==="https:"?"wss:":"ws:"}//${location.host}`
}

function vu() {
    const smoothPlayback = new URLSearchParams(location.search).get('playback') !== 'legacy';
    let nextPaint = 0;
    const e = V("Disconnected"),
        t = V("disconnected"),
        n = V(""),
        o = V(!0),
        r = V("Loading…"),
        s = V(null),
        i = V(null),
        l = V(""),
        a = V(!1),
        f = V(!1),
        u = V(null),
        p = V(""),
        g = V(!1),
        _ = V(!1),
        B = V(!1),
        M = V(null),
        q = V(null),
        G = V(null),
        I = V(0),
        R = V({
            x: 0,
            y: 0,
            z: 0
        }),
        m = V({
            x: 0,
            y: 0,
            z: 0,
            w: 1
        }),
        P = V(0),
        W = V(0),
        A = V(-1),
        j = V({
            moveForward: 0,
            moveBackward: 0,
            moveLeft: 0,
            moveRight: 0,
            lookUp: 0,
            lookDown: 0,
            lookLeft: 0,
            lookRight: 0
        });
    let C = null;
    const Y = 60,
        re = 16,
        z = 120,
        $ = 42,
        Z = .3,
        ve = 5e3,
        U = 42e4;
    let L = null,
        D = null,
        Q = [],
        pe = null,
        me = null,
        ne = null,
        Pe = null,
        ge = null,
        Ie = null,
        Se = 0,
        Ee = null,
        Re = 0,
        ue = null,
        he = $,
        je = !1,
        c = [],
        d = null,
        h = 0,
        b = 0;

    function x(N) {
        Ie = N
    }
    async function k() {}
    async function y(keepLastFrame = false) {
        h++, b = h, console.log("[Transport] Disconnecting...", {
            currentSessionId: h,
            activeSessionId: b
        }), t.value = "disconnected", n.value = "", a.value = !1, f.value = !1, q.value = null, G.value = null, I.value = 0, M.value = null, fe(), ie();
        const N = L;
        if (L = null, N) try {
            console.log("[Transport] Closing old WebSocket"), N.close()
        } catch {}
        s.value = null;
        if (keepLastFrame === true) {
            t.value = "complete";
            return;
        }
        if (D) URL.revokeObjectURL(D);
        D = null;
        l.value = "";
    }

    function T(N) {
        L && L.readyState === WebSocket.OPEN ? L.send(JSON.stringify({
            type: "control",
            ts: Date.now(),
            ...N
        })) : console.warn("[Transport] Cannot send control - WebSocket not open, readyState:", L == null ? void 0 : L.readyState)
    }

    function S() {
        return L != null && L.readyState === WebSocket.OPEN
    }
    async function w(N) {
        const J = i.value !== null && i.value !== N,
            ke = new URLSearchParams(window.location.search);
        _.value = ke.get("render") === "1", B.value = ke.get("debug") === "1", g.value = _.value, t.value = "connecting", n.value = "", a.value = !1, f.value = !1, o.value = !0, r.value = J ? "Switching world…" : "Loading world…", await qt(), await y(), b = h, console.log(`[Transport] Connecting to scene: ${N}, session: ${b}`), i.value = N, ee(N, b)
    }

    function F() {
        Re++
    }

    function E(N) {
        const J = Date.now();
        Se++;
        const ke = Re;
        if (smoothPlayback && L?.film) {
            // Recorded input needs no key-change catch-up. Pace a whole batch
            // over its measured arrival gap, with a few frames held for jitter.
            const gap = Ee === null ? 1000 * ke / (N.fps || 12) : J - Ee;
            Ee = J;
            Re = 0;
            if (ke > 0 && gap > 0) {
                const period = gap / ke;
                ue = Se <= 2 ? period : 0.7 * ue + 0.3 * period;
                const reserve = Math.min(3, Math.ceil(ke / 4));
                const correction = Math.max(-0.2, Math.min(0.2, (Q.length - ke - reserve) / (2 * ke)));
                he = Math.max(re, Math.min(1000, ue / (1 + correction)));
            }
            ye();
            return;
        }
        if (Re = 0, Se === 1) {
            const xe = N.fps || 12,
                Ze = Math.max(xe - 1, 1);
            he = Math.max(re, Math.min(z, Math.round(1e3 / Ze))), console.log(`[FrameConsumer] Batch #1 complete (${ke} frames), starting consumer at ${he}ms (fps=${xe}, effective=${Ze})`), Ee = J, ye();
            return
        }
        const Ue = Ee ? J - Ee : null;
        if (Ue !== null && (ue = ue === null ? Ue : (1 - Z) * ue + Z * Ue), Ee = J, ue !== null && Q.length > 0) {
            const xe = smoothPlayback ?
                ue / Math.max(1, ke + Math.max(-1, Math.min(1, (Q.length - ke - 0.75) * 0.4))) :
                ue / Q.length,
                Ze = he;
            he = Math.max(re, Math.min(z, Math.round(xe))), Math.abs(he - Ze) >= 2 && console.log(`[FrameConsumer] Batch #${Se} complete (${ke} frames), interval: ${Ze}→${he}ms (batchGap: ${Ue}ms, avgGap: ${Math.round(ue)}ms, queueLen: ${Q.length})`)
        }
    }

    function H() {
        if (pe = null, Q.length === 0) {
            je = !1, I.value = 0;
            return
        }
        const N = Q.shift();
        if (l.value = N.url, D && URL.revokeObjectURL(D), D = N.url, c.length > 0) {
            const xe = c.shift();
            xe && (p.value = xe, d && URL.revokeObjectURL(d), d = xe)
        }
        N.clientTs > 0 && (q.value = Date.now() - N.clientTs, G.value = N.arrivalTs - N.clientTs), N.pos && (R.value = N.pos), N.rotation && (m.value = N.rotation), N.frameIdx !== void 0 && (A.value = N.frameIdx), N.keyStates && (j.value = N.keyStates), N.atMoveBound && P.value++;
        if (N.film && N.frameIdx >= N.film.length - 1 && !N.film.finished) {
            N.film.finished = true;
            window.dispatchEvent(new CustomEvent('film-end', { detail: N.film.id }));
            return;
        }
        const J = 1e-6,
            ke = !C || Math.abs(N.pos.x - C.x) > J || Math.abs(N.pos.y - C.y) > J || Math.abs(N.pos.z - C.z) > J;
        if (N.atViewBound) {
            const xe = C ? (N.pos.x - C.x).toFixed(8) : "N/A",
                Ze = C ? (N.pos.y - C.y).toFixed(8) : "N/A",
                Ae = C ? (N.pos.z - C.z).toFixed(8) : "N/A";
            console.log(`[ViewBound] atViewBound=1, posChanged=${ke}, triggered=${!ke}, posDelta=(${xe}, ${Ze}, ${Ae}), pos=(${N.pos.x.toFixed(6)}, ${N.pos.y.toFixed(6)}, ${N.pos.z.toFixed(6)}), atMoveBound=${N.atMoveBound}`)
        }
        N.atViewBound && !ke && W.value++, N.pos && (C = {
            ...N.pos
        }), I.value = Q.length;
        const Ue = Q.some(xe => xe.keyStates && Object.keys(j.value).some(Ze => !!xe.keyStates[Ze] != !!j.value[Ze]));
        if (smoothPlayback) {
            const now = performance.now();
            const interval = Ue && !N.film ? Math.min(he, 25) : he;
            nextPaint = Math.max(now + Math.min(interval, 16), nextPaint + interval);
            pe = setTimeout(H, Math.max(0, nextPaint - performance.now()));
        } else pe = setTimeout(H, Ue ? re : he)
    }

    function K() {
        je || (je = !0, nextPaint = performance.now(), pe = setTimeout(H, 0))
    }

    function ae() {
        Se = 0, Ee = null, Re = 0, ue = null, he = $
    }

    function ye() {
        je || (console.log("[FrameConsumer] Starting batch-based adaptive frame consumer"), Q.length > 0 && K())
    }

    function fe() {
        console.log(`[FrameConsumer] Stopping, queue length: ${Q.length}`), je = !1, pe && (clearTimeout(pe), pe = null);
        let N = 0;
        for (const J of Q) URL.revokeObjectURL(J.url), N++;
        for (const J of c) J && URL.revokeObjectURL(J);
        N > 0 && console.log(`[FrameConsumer] Revoked ${N} blob URLs from queue`), Q = [], c = [], d && (URL.revokeObjectURL(d), d = null), p.value = ""
    }

    function Oe() {
        L && L.readyState === WebSocket.OPEN && (L.send(JSON.stringify({
            type: "ping"
        })), ge = Date.now(), console.log("[Heartbeat] Ping sent"))
    }

    function Be() {
        ie(), Pe = Date.now(), ge = Date.now(), me = setInterval(() => {
            ge && Date.now() - ge >= ve && Oe()
        }, 500), ne = setInterval(() => {
            if (!Pe) return;
            Date.now() - Pe > U && (console.error("[Transport] Heartbeat timeout - no data received, disconnecting"), y(), t.value = "error", n.value = "connection", e.value = "Connection timeout (no data)", o.value = !0, r.value = "Connection timeout. Please check network or reconnect")
        }, 500)
    }

    function ie() {
        me && (clearInterval(me), me = null), ne && (clearInterval(ne), ne = null), Pe = null, ge = null
    }

    function O() {
        Pe = Date.now(), ge && Date.now() - ge >= ve && Oe(), t.value === "error" && (t.value = "connected")
    }

    function ee(N, J) {
        const ke = `${gu()}/ws/frames`;
        console.log(`[Transport TCP] Session ${J} connecting to ${ke}`), e.value = "WS(frames) connecting…", r.value = "Loading world…";
        const Ue = () => {
                const Ae = J === b;
                return Ae || console.log(`[Transport TCP] Session ${J} is stale, ignoring event (current: ${b})`), Ae
            },
            xe = new WebSocket(ke);
        xe.binaryType = "blob", L = xe;
        let Ze = !0;
        xe.onopen = () => {
            if (!Ue()) return;
            console.log(`[Transport TCP] Session ${J} WebSocket connected`), t.value = "connecting", e.value = "WS(frames) connected";
            const route = window.filmRoutes?.get(N);
            const film = route && new URLSearchParams(location.search).get('mode') !== 'free'
                ? { id: N, length: route, finished: false } : null;
            xe.film = film;
            window.dispatchEvent(new Event("rtvm-scene-start"));
            const Ae = {
                type: "start",
                film_route: !!film,
                scene: N
            };
            g.value && (Ae.debug_render = !0);
            Ae.view_cone_angle = 180;
            const Mt = new URLSearchParams(location.search);
            for (const Mn of ["sector_radius", "sector_angle", "view_cone_angle", "move_speed", "rot_speed"]) {
                const en = Mt.get(Mn);
                en !== null && (Ae[Mn] = parseFloat(en))
            }
            const Ot = Mt.get("repeat");
            Ot !== null && (Ae.repeat = parseInt(Ot, 10));
            const En = Mt.get("pause");
            En !== null && (Ae.pause = En.split(",").map(Number));
            const Me = Mt.get("lookat");
            Me !== null && (Ae.lookat = Me.split(",").map(Number)), xe.send(JSON.stringify(Ae)), console.log(`[Transport TCP] Session ${J} sent start message for scene: ${N}${g.value?" (debug_render)":""}`), ae(), Be()
        }, xe.onmessage = async Ae => {
            if (!Ue()) return;
            if (O(), typeof Ae.data == "string") {
                try {
                    const se = JSON.parse(Ae.data);
                    if (se.type === "pong") {
                        console.log(`[Transport TCP] Session ${J} received pong`);
                        return
                    }
                    if (se.type === "timeup") {
                        console.log(`[Transport TCP] Session ${J} received timeup from server`), u.value && typeof u.value == "function" && u.value(), xe && xe.readyState === WebSocket.OPEN && xe.close();
                        return
                    }
                    if (se.type === "completed") {
                        window.dispatchEvent(new Event("rtvm-scene-completed"));
                        console.log(`[Transport TCP] Session ${J} received completed from server:`, `segments=${se.total_segments}, frames=${se.total_frames}`);
                        return
                    }
                    if (se.type === "status") se.segment_id !== void 0 && se.fps !== void 0 && E(se);
                    else if (se.type === "performance") Ie && Ie.handlePerformanceUpdate && Ie.handlePerformanceUpdate(se);
                    else if (se.type === "map_data") M.value = {
                        map: se.map,
                        resolution: se.resolution,
                        rows: se.rows,
                        cols: se.cols,
                        initial_pos: se.initial_pos,
                        lookat: se.lookat,
                        repeat: se.repeat,
                        pause: se.pause
                    }, console.log(`[Transport TCP] Session ${J} received map_data (${se.rows}x${se.cols})`);
                    else if (se.type === "queue_status") se.status === "waiting" ? (f.value = !0, t.value = "connecting", o.value = !0, r.value = `In queue… (Position ${se.position})`) : se.status === "active" && (f.value = !1, t.value = "connecting", r.value = "Resources allocated, connecting…");
                    else if (se.type === "error") {
                        let Pn = "",
                            Rn = "server",
                            An = "",
                            $n = "";
                        se.error === "server_busy" ? (Rn = "high_demand", $n = `Server busy: ${se.message||"All resources occupied, please try again later"}`, An = "Server busy", Pn = `reason: ${se.message||"all slots occupied"}`) : se.error === "queue_timeout" ? (Rn = "queue_timeout", $n = `Queue timeout: ${se.message||"Waited too long, please reconnect"}`, An = "Queue timeout", Pn = "timeout after waiting in queue") : (Rn = "server", An = `Backend error: ${se.error||"unknown"}`, $n = `Error occurred: ${se.message||se.error||"Unknown error"}`, Pn = `error: ${se.error}, message: ${se.message||"none"}`), console.error(`[Transport TCP] Session ${J} backend error - ${Pn}`), y(), t.value = "error", n.value = Rn, f.value = !1, o.value = !0, r.value = $n, e.value = An
                    }
                } catch (se) {
                    console.error(`[Transport TCP] Session ${J} failed to parse message:`, se)
                }
                return
            }
            const Mt = 51,
                Ot = Ae.data;
            if (!(Ot instanceof Blob) || Ot.size < Mt + 1) return;
            const En = await Ot.slice(0, Mt).arrayBuffer(),
                Me = new DataView(En),
                Mn = Me.getUint8(0),
                en = Me.getInt32(1, !0),
                Ln = Me.getFloat64(5, !0),
                co = Me.getFloat32(13, !0),
                uo = Me.getFloat32(17, !0),
                fo = Me.getFloat32(21, !0),
                nr = Me.getFloat32(25, !0),
                or = Me.getFloat32(29, !0),
                rr = Me.getFloat32(33, !0),
                sr = Me.getFloat32(37, !0),
                ir = Me.getUint8(41),
                lr = Me.getUint8(42),
                ar = {
                    moveForward: Me.getUint8(43),
                    moveBackward: Me.getUint8(44),
                    moveLeft: Me.getUint8(45),
                    moveRight: Me.getUint8(46),
                    lookUp: Me.getUint8(47),
                    lookDown: Me.getUint8(48),
                    lookLeft: Me.getUint8(49),
                    lookRight: Me.getUint8(50)
                },
                ui = Ot.slice(Mt),
                tn = URL.createObjectURL(ui);
            if (Mn === 1) {
                const se = c.indexOf(null);
                se !== -1 ? c[se] = tn : URL.revokeObjectURL(tn)
            } else if (F(), Ze) l.value = tn, D && URL.revokeObjectURL(D), D = tn, Ze = !1, a.value = !0, t.value = "connected", o.value = !1, R.value = {
                x: co,
                y: uo,
                z: fo
            }, m.value = {
                x: nr,
                y: or,
                z: rr,
                w: sr
            }, A.value = en, j.value = ar, ir && P.value++, lr && W.value++, C = {
                x: co,
                y: uo,
                z: fo
            }, Ln > 0 && (q.value = Date.now() - Ln, G.value = Date.now() - Ln), console.log(`[Transport TCP] Session ${J} first frame received - displayed immediately`);
            else {
                for (Q.push({
                        url: tn,
                        clientTs: Ln,
                        arrivalTs: Date.now(),
                        pos: {
                            x: co,
                            y: uo,
                            z: fo
                        },
                        rotation: {
                            x: nr,
                            y: or,
                            z: rr,
                            w: sr
                        },
                        atMoveBound: ir,
                        atViewBound: lr,
                        film: xe.film,
                        frameIdx: en,
                        keyStates: ar
                    }), c.push(null); Q.length > Y;) {
                    URL.revokeObjectURL(Q.shift().url);
                    const se = c.shift();
                    se && URL.revokeObjectURL(se)
                }
                Se >= 1 && K(), I.value = Q.length
            }
        }, xe.onclose = Ae => {
            if (console.log(`[Transport TCP] Session ${J} WebSocket closed (code: ${Ae.code}, clean: ${Ae.wasClean})`), !Ue()) {
                console.log(`[Transport TCP] Session ${J} closed (inactive session, NOT cleaning up shared resources)`);
                return
            }
            if (console.log(`[Transport TCP] Session ${J} closed (active session, cleaning up)`), fe(), ie(), t.value === "error") {
                console.log(`[Transport TCP] Session ${J} keeping existing error state`);
                return
            }
            t.value = "error", n.value = "connection", o.value = !0, Ae.wasClean ? r.value = "Connection closed by server. Please reconnect" : r.value = "Connection closed unexpectedly. Please reconnect"
        }, xe.onerror = Ae => {
            Ue() && (console.error(`[Transport TCP] Session ${J} WebSocket error:`, Ae), y(), t.value = "error", n.value = "connection", e.value = "WS(frames) connection error", o.value = !0, r.value = "Network connection failed. Please check network or backend service")
        }
    }
    return {
        status: e,
        connectionState: t,
        errorType: n,
        loading: o,
        loadingText: r,
        sessionId: s,
        currentScene: i,
        frameSrc: l,
        renderFrameSrc: p,
        debugRenderEnabled: g,
        renderPipEnabled: _,
        debugPipEnabled: B,
        mapData: M,
        firstFrameReceived: a,
        isInQueue: f,
        onTimeUp: u,
        roundTripLatency: q,
        receiveLatency: G,
        pendingFrames: I,
        cameraPos: R,
        cameraRotation: m,
        atMoveBound: P,
        atViewBound: W,
        frameIndex: A,
        keyStates: j,
        init: k,
        connect: w,
        disconnect: y,
        sendControl: T,
        isConnected: S,
        setCamera: x
    }
}

function mu(e, t) {
    const n = new URLSearchParams(location.search),
        o = parseFloat(n.get("move_speed") || "0.1"),
        r = parseFloat(n.get("boost") || "1.5"),
        s = parseFloat(n.get("mouse_look_gain") || "0.001"),
        i = parseFloat(n.get("look_joy_gain") || "0.005"),
        l = parseFloat(n.get("kb_look_gain") || "0.01"),
        a = n.get("log_level") || "INFO";
    console.log("[Camera] Control Parameters:"), console.log("  MOVE_SPEED:", o), console.log("  BOOST_FACTOR:", r), console.log("  MOUSE_LOOK_GAIN:", s), console.log("  LOOK_JOY_GAIN:", i), console.log("  KB_LOOK_GAIN:", l), console.log("  Effective boost speed:", o * r), console.log("  Log Level:", a);
    const f = bt({
            x: 0,
            y: 0
        }),
        u = bt({
            x: 0,
            y: 0
        }),
        p = bt({
            x: 0,
            y: 0
        }),
        g = bt({
            x: 0,
            y: 0
        }),
        _ = bt({
            x: 0,
            y: 0
        }),
        B = V(!1),
        M = V(!1),
        q = V(!1),
        G = 20;
    console.log("[Camera] Balanced sending: interval=20ms (50 Hz)"), console.log("  Strategy: Balance between low latency and natural playback speed");
    const I = new Set;
    let R = 0,
        m = null;
    const P = bt({
            actualFps: 0,
            bufferDepth: 0,
            maxBufferSize: 48
        }),
        W = {
            totalSent: 0,
            lastLogTime: 0
        };

    function A(D) {
        I.add(D.code)
    }

    function j(D) {
        I.delete(D.code)
    }

    function C() {
        q.value = !0
    }

    function Y() {
        q.value = !1
    }

    function re(D, Q) {
        _.x += D * s, _.y -= Q * s
    }

    function z() {
        let D = 0,
            Q = 0;
        I.has("KeyW") && (Q += 1), I.has("KeyS") && (Q -= 1), I.has("KeyA") && (D -= 1), I.has("KeyD") && (D += 1), D += f.x, Q += -f.y;
        const pe = Math.hypot(D, Q);
        return pe > 1 && (D /= pe, Q /= pe), [D, 0, Q]
    }

    function $(D) {
        const {
            buffer_depth: Q,
            max_buffer_size: pe,
            actual_fps: me
        } = D;
        P.actualFps = me || 0, P.bufferDepth = Q || 0, P.maxBufferSize = pe || 48, a === "DEBUG" && console.log(`[Camera] 📊 Perf: FPS=${me==null?void 0:me.toFixed(1)}, Buffer=${Q}/${pe}, SendInterval=${G}ms`)
    }

    function Z() {
        const D = performance.now(),
            Q = (D - R) / 1e3;
        if (D - R < G) return;
        R = D;
        const pe = z();
        B.value || (g.x = pe[0], g.y = -pe[2]);
        let me = 0,
            ne = 0;
        I.has("ArrowLeft") && (me -= 1), I.has("ArrowRight") && (me += 1), I.has("ArrowUp") && (ne += 1), I.has("ArrowDown") && (ne -= 1);
        const Pe = [_.x + u.x * i + me * l, _.y - u.y * i + ne * l];
        if (_.x = 0, _.y = 0, !M.value && !q.value && (me !== 0 || ne !== 0 ? (p.x = me, p.y = -ne) : (p.x *= .82, p.y *= .82, Math.abs(p.x) < .01 && (p.x = 0), Math.abs(p.y) < .01 && (p.y = 0))), !t()) return;
        const ge = I.has("ShiftLeft") || I.has("ShiftRight") ? r : 1,
            Ie = [pe[0] * o * ge, 0, pe[2] * o * ge];
        if (W.totalSent++, W.totalSent % 200 === 0) {
            const Se = D - W.lastLogTime,
                Ee = Se > 0 ? 200 / (Se / 1e3) : 0,
                Re = Se > 0 ? Se / 200 : 0;
            W.lastLogTime = D, a === "DEBUG" && console.log(`[Camera] 📤 Send: #${W.totalSent}, Rate=${Ee.toFixed(1)} ops/s, ActualInterval=${Re.toFixed(1)}ms, ConfigInterval=${G}ms`)
        }
        e({
            dt: Q,
            move_local: Ie,
            look_delta: Pe
        })
    }

    function ve(D, Q) {
        f.x = Math.max(-1, Math.min(1, D)), f.y = Math.max(-1, Math.min(1, Q))
    }

    function U(D, Q) {
        u.x = Math.max(-1, Math.min(1, D)), u.y = Math.max(-1, Math.min(1, Q))
    }

    function L() {
        f.x = 0, f.y = 0, u.x = 0, u.y = 0, _.x = 0, _.y = 0, p.x = 0, p.y = 0, g.x = 0, g.y = 0, t() && e({
            recenter: !0
        })
    }
    return at(() => {
        window.addEventListener("keydown", A), window.addEventListener("keyup", j), R = performance.now(), m = setInterval(Z, 10)
    }), ct(() => {
        window.removeEventListener("keydown", A), window.removeEventListener("keyup", j), I.clear(), m && (clearInterval(m), m = null)
    }), {
        joy: f,
        lookJoy: u,
        lookViz: p,
        moveKnob: g,
        joyActive: B,
        lookJoyActive: M,
        isDragging: q,
        handleDragStart: C,
        handleDragEnd: Y,
        handleDragLook: re,
        updateJoy: ve,
        updateLookJoy: U,
        recenter: L,
        handlePerformanceUpdate: $,
        performanceStats: P
    }
}

function yu() {
    const e = V([]);
    async function t() {
        try {
            const n = hu(),
                r = await (await fetch(`${n}/api/scenes`)).json();
            e.value = (r.scenes || []).map(s => ({
                ...s,
                thumbnail: s.thumbnail ? `${n}${s.thumbnail}` : s.thumbnail
            }))
        } catch (n) {
            console.error("[useScenes] fetch failed:", n), e.value = []
        }
    }
    return {
        scenes: e,
        fetchScenes: t
    }
}
const bu = {
        class: "w-full flex justify-between items-center z-10 shrink-0 pl-4 pr-4 py-1"
    },
    xu = ["href"],
    wu = {
        class: "flex items-center gap-2 sm:gap-3"
    },
    _u = {
        key: 0,
        width: "20",
        height: "20",
        viewBox: "0 0 24 24",
        fill: "none",
        stroke: "currentColor",
        "stroke-width": "1.5",
        "stroke-linecap": "round",
        "stroke-linejoin": "round"
    },
    ku = {
        key: 1,
        width: "20",
        height: "20",
        viewBox: "0 0 24 24",
        fill: "none",
        stroke: "currentColor",
        "stroke-width": "1.5",
        "stroke-linecap": "round",
        "stroke-linejoin": "round"
    },
    Su = ["href"],
    Cu = {
        class: "flex-1 flex items-center justify-center min-h-0 overflow-hidden relative"
    },
    Tu = {
        class: "flex flex-col px-5 pt-0 sm:pt-5 flex-1 min-h-0 overflow-hidden"
    },
    Eu = {
        class: "shrink-0 flex flex-col pb-6 sm:pb-8"
    },
    Mu = {
        key: 0,
        class: "flex justify-center shrink-0 z-10 py-2"
    },
    Lu = {
        class: "flex flex-col gap-2 items-center justify-center"
    },
    Pu = {
        key: 0,
        class: "relative flex justify-between items-center shrink-0 z-10 min-h-[96px] sm:min-h-[112px] px-5 sm:px-10 py-2"
    },
    Ru = {
        class: "scale-[0.85] sm:scale-100 origin-center relative z-20"
    },
    Au = {
        class: "absolute left-1/2 -translate-x-1/2 flex flex-col gap-2 shrink-0 z-10 items-center justify-center"
    },
    $u = {
        class: "scale-[0.85] sm:scale-100 origin-center relative z-20"
    },
    Yr = "rtvm_geo_country_code",
    Du = 600 * 1e3,
    Ou = {
        __name: "App",
        setup(e) {
            const t = vu(),
                {
                    status: n,
                    connectionState: o,
                    errorType: r,
                    loading: s,
                    loadingText: i,
                    currentScene: l,
                    frameSrc: a,
                    renderFrameSrc: f,
                    renderPipEnabled: u,
                    debugPipEnabled: p,
                    mapData: g,
                    firstFrameReceived: _,
                    isInQueue: B,
                    onTimeUp: M,
                    roundTripLatency: q,
                    receiveLatency: G,
                    pendingFrames: I,
                    cameraPos: R,
                    cameraRotation: m,
                    atMoveBound: P,
                    atViewBound: W,
                    frameIndex: A,
                    keyStates: j,
                    init: C,
                    connect: Y,
                    disconnect: re,
                    sendControl: z,
                    isConnected: $
                } = t,
                Z = mu(z, $),
                {
                    moveKnob: ve,
                    lookViz: U,
                    joyActive: L,
                    lookJoyActive: D,
                    handleDragStart: Q,
                    handleDragEnd: pe,
                    handleDragLook: me,
                    updateJoy: ne,
                    updateLookJoy: Pe,
                    recenter: ge,
                    handlePerformanceUpdate: Ie,
                    performanceStats: Se
                } = Z;
            t.setCamera(Z);
            const {
                scenes: Ee,
                fetchScenes: Re
            } = yu(), ue = V(!0), he = V(!1), je = V(!1);

            function c() {
                return Intl.DateTimeFormat().resolvedOptions().timeZone === "Asia/Shanghai"
            }

            function d() {
                try {
                    const ie = JSON.parse(sessionStorage.getItem(Yr) || "null");
                    return !ie || Date.now() - ie.timestamp > Du ? null : ie.countryCode
                } catch {
                    return null
                }
            }

            function h(ie) {
                try {
                    sessionStorage.setItem(Yr, JSON.stringify({
                        countryCode: ie,
                        timestamp: Date.now()
                    }))
                } catch {}
            }
            async function b(ie, O = 2500) {
                const ee = new AbortController,
                    N = setTimeout(() => ee.abort(), O);
                try {
                    const J = await fetch(ie, {
                        signal: ee.signal,
                        cache: "no-store"
                    });
                    if (!J.ok) throw new Error(`Geo lookup failed: ${J.status}`);
                    return await J.json()
                } finally {
                    clearTimeout(N)
                }
            }
            async function x() {
                return null
            }
            async function k() {
                if (!c()) return !1;
                const ie = await x();
                return ie ? ie !== "CN" : !1
            }
            const y = ze(() => "/world/"),
                T = ze(() => ({
                    up: !!j.value.moveForward,
                    down: !!j.value.moveBackward,
                    left: !!j.value.moveLeft,
                    right: !!j.value.moveRight
                })),
                S = ze(() => ({
                    up: !!j.value.lookUp,
                    down: !!j.value.lookDown,
                    left: !!j.value.lookLeft,
                    right: !!j.value.lookRight
                })),
                w = V(!1),
                F = V(0);

            function E(ie) {
                window.location.href = ie
            }

            function H(ie) {
                const O = ie.key.toLowerCase();
                O === "r" && ge(), O === "enter" && fe()
            }
            let K = null;
            const guided = new URLSearchParams(location.search).get('mode') !== 'free';
            const hasFilm = ze(() => Ee.value.some(scene => scene.film_route));
            const finishFilm = ({ detail }) => {
                const index = Ee.value.findIndex(scene => scene.id === detail);
                if (detail !== l.value || index < 0) return;
                if (index + 1 < Ee.value.length) ae(Ee.value[index + 1].id);
                else {
                    re(true);
                    window.dispatchEvent(new Event('rtvm-scene-completed'));
                }
            };
            function switchMode(film) {
                if (guided === film) return;
                const url = new URL(location.href);
                url.searchParams.set('mode', film ? 'film' : 'free');
                location.assign(url);
            }
            async function ae(ie) {
                K && (clearTimeout(K), K = null), w.value && (w.value = !1), F.value++;
                const O = new URL(window.location.href);
                O.searchParams.set("world", ie), window.history.replaceState({}, "", O.toString()), await new Promise(ee => {
                    K = setTimeout(ee, 300)
                }), K = null;
                try {
                    await Y(ie)
                } catch (ee) {
                    console.error(ee), n.value = `Connection failed: ${String(ee)}`, s.value = !0, i.value = "Connection failed (Please retry)"
                }
            }

            function ye() {
                w.value = !0, re()
            }
            async function fe() {
                w.value = !1, F.value++, l.value && await ae(l.value)
            }
            const Oe = ze(() => w.value || o.value === "error");

            function Be({
                dx: ie,
                dy: O
            }) {
                me(ie, O)
            }
            return at(async () => {
                je.value = await k(), window.addEventListener("keydown", H), M.value = ye, window.addEventListener("beforeunload", () => {
                    console.log("[App] Page unloading, disconnecting..."), re()
                });
                const ie = /iPhone|iPad|iPod|Android|Mobile/.test(navigator.userAgent);
                if (console.log("[App] Running on mobile/tablet device:", ie), ie || (he.value = !0), ie) {
                    let N = null;
                    const J = 3e3;
                    document.addEventListener("visibilitychange", () => {
                        if (document.visibilityState === "hidden") console.log("[App] Mobile device went to background"), N = Date.now();
                        else if (document.visibilityState === "visible" && N) {
                            const ke = Date.now() - N;
                            if (console.log(`[App] Mobile device returned to foreground after ${(ke/1e3).toFixed(1)}s`), ke > J) {
                                console.log("[App] Background duration exceeded threshold, reloading...");
                                const Ue = l.value;
                                if (Ue) {
                                    const xe = new URL(window.location.href);
                                    xe.searchParams.set("world", Ue), window.location.href = xe.toString()
                                } else window.location.reload()
                            } else console.log("[App] Quick switch detected, skipping reload"), N = null
                        }
                    })
                }
                document.body.style.overscrollBehavior = "none", document.documentElement.style.overscrollBehavior = "none", await Promise.all([C(), Re()]);
                window.filmRoutes = new Map(Ee.value.filter(x => x.film_route).map(x => [x.id, x.film_route]));
                window.addEventListener('film-end', finishFilm);
                const ee = new URLSearchParams(window.location.search).get("world");
                ee && Ee.value.some(N => N.id === ee) ? (console.log("[App] Restoring scene from URL:", ee), await ae(ee)) : Ee.value.length > 0 && await ae(Ee.value[0].id)
            }), ct(() => {
                window.removeEventListener('film-end', finishFilm);
                window.removeEventListener("keydown", H), console.log("[App] Component unmounting, disconnecting..."), re()
            }), (ie, O) => (X(), te("div", {
                class: de(["fixed inset-0 transition-colors duration-500 ease-in-out flex flex-col overflow-hidden select-none", ue.value ? "bg-zinc-800 text-zinc-100" : "bg-white text-zinc-900"]),
                style: {
                    "touch-action": "none"
                },
                onTouchstart: O[15] || (O[15] = Ke(() => {}, ["prevent"]))
            }, [Le(Pr, {
                name: "slide"
            }, {
                default: Ro(() => [je.value ? (X(), Zt(pu, {
                    key: 0,
                    "is-dark-mode": ue.value,
                    onClose: O[0] || (O[0] = ee => je.value = !1)
                }, null, 8, ["is-dark-mode"])) : $e("", !0)]),
                _: 1
            }), v("div", bu, [v("a", {
                href: y.value,
                class: "flex items-center gap-2 opacity-90 no-underline",
                style: {
                    color: "inherit"
                },
                onTouchend: O[1] || (O[1] = Ke(ee => E(y.value), ["stop", "prevent"]))
            }, "TTT-Scene", 40, xu), v("div", wu, [v("div", { class: "film-tabs", style: { display: hasFilm.value ? "flex" : "none" }, role: "group", "aria-label": "Camera mode" },
                [[true, "Film route"], [false, "Free explore"]].map(([mode, label]) => v("button", {
                    type: "button", "aria-pressed": String(mode === guided), onClick: () => switchMode(mode),
                    onTouchend: Ke(() => switchMode(mode), ["stop", "prevent"])
                }, label)), 4), v("button", {
                class: de(["p-2 rounded-full transition-all hover:scale-110 active:scale-95 hidden md:block", ue.value ? "bg-transparent text-zinc-400 hover:text-zinc-100 hover:bg-zinc-700/50" : "bg-transparent text-zinc-400 hover:text-zinc-800 hover:bg-zinc-100/80", he.value && "text-blue-400 hover:text-blue-300"]),
                onClick: O[2] || (O[2] = ee => he.value = !he.value),
                onTouchend: O[3] || (O[3] = Ke(ee => he.value = !he.value, ["stop", "prevent"]))
            }, [...O[17] || (O[17] = [v("svg", {
                width: "20",
                height: "20",
                viewBox: "0 0 24 24",
                fill: "none",
                stroke: "currentColor",
                "stroke-width": "1.5",
                "stroke-linecap": "round",
                "stroke-linejoin": "round"
            }, [v("rect", {
                x: "2",
                y: "4",
                width: "20",
                height: "16",
                rx: "2"
            }), v("path", {
                d: "M6 8h.001M10 8h.001M14 8h.001M18 8h.001M8 12h.001M12 12h.001M16 12h.001M7 16h10"
            })], -1)])], 34), v("button", {
                class: de(["p-2 rounded-full transition-all hover:scale-110 active:scale-95", ue.value ? "bg-transparent text-zinc-400 hover:text-zinc-100 hover:bg-zinc-700/50" : "bg-transparent text-zinc-400 hover:text-zinc-800 hover:bg-zinc-100/80"]),
                onClick: O[4] || (O[4] = ee => ue.value = !ue.value),
                onTouchend: O[5] || (O[5] = Ke(ee => ue.value = !ue.value, ["stop", "prevent"]))
            }, [ue.value ? (X(), te("svg", _u, [...O[18] || (O[18] = [v("path", {
                d: "M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"
            }, null, -1)])])) : (X(), te("svg", ku, [...O[19] || (O[19] = [v("circle", {
                cx: "12",
                cy: "12",
                r: "4"
            }, null, -1), v("path", {
                d: "M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"
            }, null, -1)])]))], 34)])]), v("div", Cu, [v("div", {
                class: de(["w-full h-full sm:w-full sm:h-auto sm:max-w-[960px] sm:max-h-[88vh] flex flex-col overflow-hidden relative transition-colors duration-500 ease-in-out", "pt-0", ue.value ? "bg-zinc-800" : "bg-white", "sm:rounded-[48px] sm:border", ue.value ? "sm:border-zinc-700 sm:shadow-[0_20px_60px_-12px_rgba(0,0,0,0.5)]" : "sm:border-zinc-100 sm:shadow-[0_20px_60px_-12px_rgba(0,0,0,0.15)]"])
            }, [v("div", Tu, [Le(tu, {
                loading: ce(s),
                "loading-text": ce(i),
                "frame-src": ce(a),
                "is-keyboard-mode": he.value,
                "key-states": ce(j),
                "connection-state": ce(o),
                "error-type": ce(r),
                "is-game-over": w.value,
                "is-in-queue": ce(B),
                "render-frame-src": ce(f),
                "render-pip-enabled": ce(u),
                "debug-pip-enabled": ce(p),
                "map-data": ce(g),
                "round-trip-latency": ce(q),
                "receive-latency": ce(G),
                "pending-frames": ce(I),
                "camera-pos": ce(R),
                "camera-rotation": ce(m),
                "at-move-bound": ce(P),
                "at-view-bound": ce(W),
                "frame-index": ce(A),
                "left-dir": T.value,
                "right-dir": S.value,
                onDragStart: ce(Q),
                onDragEnd: ce(pe),
                onDragLook: Be
            }, null, 8, ["loading", "loading-text", "frame-src", "is-keyboard-mode", "key-states", "connection-state", "error-type", "is-game-over", "is-in-queue", "render-frame-src", "render-pip-enabled", "debug-pip-enabled", "map-data", "round-trip-latency", "receive-latency", "pending-frames", "camera-pos", "camera-rotation", "at-move-bound", "at-view-bound", "frame-index", "left-dir", "right-dir", "onDragStart", "onDragEnd"]), (X(), Zt(uu, {
                key: F.value,
                "connection-state": ce(o),
                "loading-text": ce(i),
                "is-game-over": w.value,
                "first-frame-received": ce(_),
                onTimeout: ye
            }, null, 8, ["connection-state", "loading-text", "is-game-over", "first-frame-received"]))]), v("div", Eu, [he.value ? (X(), te("div", Mu, [v("div", Lu, [Oe.value ? (X(), te("button", {
                key: 0,
                class: de(["flex items-center gap-1.5 px-2.5 py-2 border rounded-full shadow-sm active:scale-95 transition-all duration-500 ease-in-out min-w-[72px] justify-center", ue.value ? "bg-zinc-700/50 border-zinc-600/50 text-zinc-300 hover:bg-zinc-700 hover:text-white" : "bg-zinc-50/80 border-zinc-100 text-zinc-500 hover:bg-white"]),
                onClick: fe,
                onTouchend: Ke(fe, ["stop", "prevent"])
            }, [...O[20] || (O[20] = [v("svg", {
                width: "14",
                height: "14",
                viewBox: "0 0 24 24",
                fill: "none",
                stroke: "currentColor",
                "stroke-width": "2",
                "stroke-linecap": "round",
                "stroke-linejoin": "round",
                class: "opacity-70 shrink-0"
            }, [v("polygon", {
                points: "6 3 20 12 6 21 6 3"
            })], -1), v("span", {
                class: "text-[10px] font-mono tracking-wider leading-none uppercase"
            }, "start", -1)])], 34)) : (X(), te("button", {
                key: 1,
                class: de(["flex items-center gap-1.5 px-2.5 py-2 border rounded-full shadow-sm active:scale-95 transition-all duration-500 ease-in-out min-w-[72px] justify-center", ue.value ? "bg-zinc-700/50 border-zinc-600/50 text-zinc-300 hover:bg-zinc-700 hover:text-white" : "bg-zinc-50/80 border-zinc-100 text-zinc-500 hover:bg-white"]),
                onClick: O[7] || (O[7] = (...ee) => ce(ge) && ce(ge)(...ee)),
                onTouchend: O[8] || (O[8] = Ke((...ee) => ce(ge) && ce(ge)(...ee), ["stop", "prevent"]))
            }, [...O[21] || (O[21] = [Fo('<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="opacity-70 shrink-0"><path d="M21 12a9 9 0 0 0-9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"></path><path d="M3 3v5h5"></path><path d="M3 12a9 9 0 0 0 9 9 9.75 9.75 0 0 0 6.74-2.74L21 16"></path><path d="M16 16h5v5"></path></svg><span class="text-[10px] font-mono tracking-wider leading-none uppercase">reset</span>', 2)])], 34))])])) : $e("", !0), Le(Pr, {
                name: "slide"
            }, {
                default: Ro(() => [he.value ? $e("", !0) : (X(), te("div", Pu, [v("div", Ru, [Le(Gr, {
                    "external-x": ce(ve).x,
                    "external-y": ce(ve).y,
                    "is-dark-mode": ue.value,
                    "onUpdate:value": O[9] || (O[9] = ({
                        x: ee,
                        y: N
                    }) => ce(ne)(ee, N)),
                    onActiveChange: O[10] || (O[10] = ee => L.value = ee)
                }, null, 8, ["external-x", "external-y", "is-dark-mode"])]), v("div", Au, [Oe.value ? (X(), te("button", {
                    key: 0,
                    class: de(["flex items-center gap-1.5 px-2.5 py-2 border rounded-full shadow-sm active:scale-95 transition-all duration-500 ease-in-out min-w-[72px] justify-center", ue.value ? "bg-zinc-700/50 border-zinc-600/50 text-zinc-300 hover:bg-zinc-700 hover:text-white" : "bg-zinc-50/80 border-zinc-100 text-zinc-500 hover:bg-white"]),
                    onClick: fe,
                    onTouchend: Ke(fe, ["stop", "prevent"])
                }, [...O[22] || (O[22] = [v("svg", {
                    width: "14",
                    height: "14",
                    viewBox: "0 0 24 24",
                    fill: "none",
                    stroke: "currentColor",
                    "stroke-width": "2",
                    "stroke-linecap": "round",
                    "stroke-linejoin": "round",
                    class: "opacity-70 shrink-0"
                }, [v("polygon", {
                    points: "6 3 20 12 6 21 6 3"
                })], -1), v("span", {
                    class: "text-[10px] font-mono tracking-wider leading-none uppercase"
                }, "start", -1)])], 34)) : (X(), te("button", {
                    key: 1,
                    class: de(["flex items-center gap-1.5 px-2.5 py-2 border rounded-full shadow-sm active:scale-95 transition-all duration-500 ease-in-out min-w-[72px] justify-center", ue.value ? "bg-zinc-700/50 border-zinc-600/50 text-zinc-300 hover:bg-zinc-700 hover:text-white" : "bg-zinc-50/80 border-zinc-100 text-zinc-500 hover:bg-white"]),
                    onClick: O[11] || (O[11] = (...ee) => ce(ge) && ce(ge)(...ee)),
                    onTouchend: O[12] || (O[12] = Ke((...ee) => ce(ge) && ce(ge)(...ee), ["stop", "prevent"]))
                }, [...O[23] || (O[23] = [v("svg", {
                    width: "14",
                    height: "14",
                    viewBox: "0 0 24 24",
                    fill: "none",
                    stroke: "currentColor",
                    "stroke-width": "2",
                    "stroke-linecap": "round",
                    "stroke-linejoin": "round",
                    class: "opacity-70 shrink-0"
                }, [v("path", {
                    d: "M21 12a9 9 0 0 0-9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"
                }), v("path", {
                    d: "M3 3v5h5"
                }), v("path", {
                    d: "M3 12a9 9 0 0 0 9 9 9.75 9.75 0 0 0 6.74-2.74L21 16"
                }), v("path", {
                    d: "M16 16h5v5"
                })], -1), v("span", {
                    class: "text-[10px] font-mono tracking-wider leading-none uppercase"
                }, "reset", -1)])], 34))]), v("div", $u, [Le(Gr, {
                    "external-x": ce(U).x,
                    "external-y": ce(U).y,
                    "is-dark-mode": ue.value,
                    "onUpdate:value": O[13] || (O[13] = ({
                        x: ee,
                        y: N
                    }) => ce(Pe)(ee, N)),
                    onActiveChange: O[14] || (O[14] = ee => D.value = ee)
                }, null, 8, ["external-x", "external-y", "is-dark-mode"])])]))]),
                _: 1
            }), v("div", {
                class: de(["z-10 px-5 pb-1", he.value ? "pt-5" : "pt-3"])
            }, [Le(lu, {
                scenes: ce(Ee),
                "current-scene": ce(l),
                "is-dark-mode": ue.value,
                onSelect: ae
            }, null, 8, ["scenes", "current-scene", "is-dark-mode"])], 2)])], 2)])], 34))
        }
    },
    zu = new URLSearchParams(location.search);
zu.get("debug") === "1" && pi(() => import("./eruda-C0YrGp5c.js").then(e => e.e), []).then(e => {
    e.default.init(), console.log("[Debug] Eruda initialized - mobile debugging enabled"), console.log("[Debug] Current URL:", location.href), console.log("[Debug] User Agent:", navigator.userAgent)
}).catch(e => {
    console.error("[Debug] Failed to load Eruda:", e)
});
Ia(Ou).mount("#app");
