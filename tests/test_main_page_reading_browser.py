import pytest

from test_main_page_audio_gate_browser import main_page


def _prepare(page, *, width=1280, height=800, mode=None):
    page.set_viewport_size({"width": width, "height": height})
    page.evaluate("""() => {
      document.getElementById('appCard').classList.add('controls-hidden');
      window.__subtitleDebug.setState({running: true});
    }""")
    if mode:
        page.locator(f'[data-mode="{mode}"]').click()


def _seed(page, count=18):
    page.evaluate("""count => {
      for (let index = 1; index <= count; index++) {
        window.__subtitleDebug.feed({type: 'sentence_committed', sentence_id: `s${index}`,
          text: `第 ${index} 条原文保留完整内容，用户可以返回查看历史记录。`});
        window.__subtitleDebug.feed({type: 'sentence_translation', sentence_id: `s${index}`,
          translation: `Sentence ${index} keeps the complete translation available for later reading.`});
      }
    }""", count)
    _wait_latest(page)


def _wait_latest(page):
    page.wait_for_function("""() => {
      const el = document.getElementById("readingFlow");
      return !window.__subtitleDebug.getState().scrollFollowState.reading.autoScrolling &&
        el.scrollHeight - el.clientHeight - el.scrollTop <= 1;
    }""")


@pytest.mark.parametrize("size", [(1280, 800), (390, 844)])
@pytest.mark.parametrize("source,target", [
    ("我们今天一起学习，所有已经说出的内容都应当完整保留。", "We learn together and keep every spoken sentence."),
    ("We learn together and keep every spoken sentence.", "我们今天一起学习，所有已经说出的内容都应当完整保留。"),
    ("今日は皆さんと一緒に学びます。話した内容はすべて残します。", "今天和大家一起学习，所有发言都应当完整保留。"),
])
def test_streaming_text_keeps_left_edge_and_all_content(main_page, size, source, target):
    page = main_page
    _prepare(page, width=size[0], height=size[1])
    page.evaluate("""({source, target}) => {
      window.__subtitleDebug.feed({type:'sentence_committed', sentence_id:'s1', text:source});
      window.__subtitleDebug.feed({type:'sentence_translation', sentence_id:'s1', translation:target});
      window.__subtitleDebug.feed({type:'partial', seq:1, text:source, tentative_text:source,
        stability:{is_stable:false, phase:'generating'}});
      window.__originalRow = document.querySelector('#readingFlow [data-sid="s1"]');
    }""", {"source": source, "target": target})
    positions = page.evaluate("""async source => {
      const samples = [];
      for (let index = 1; index <= 8; index++) {
        const tail = source.repeat(index);
        window.__subtitleDebug.feed({type:'partial', seq:index + 1, text:tail,
          tentative_text:tail, stability:{is_stable:false, phase:'generating'}});
        await new Promise(requestAnimationFrame);
        const node = document.querySelector('#readingFlow [data-sid="__tail__"] .pair-source');
        const range = document.createRange();
        range.setStart(node.firstChild, 0); range.setEnd(node.firstChild, 1);
        samples.push(range.getBoundingClientRect().left);
      }
      return samples;
    }""", source)
    _wait_latest(page)
    assert max(positions) - min(positions) < 1
    assert page.locator('#readingFlow [data-sid="__tail__"] .pair-source').inner_text() == source * 8
    assert page.locator('#readingFlow [data-sid="s1"] .pair-target').inner_text() == target
    assert page.evaluate("window.__originalRow === document.querySelector('#readingFlow [data-sid=\"s1\"]')")
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    assert page.locator("#readingFlow").evaluate("el => getComputedStyle(el).textAlign") == "start"


@pytest.mark.parametrize("mode", ["paired", "target", "source"])
def test_translation_preview_is_revised_in_place_and_never_resurrected(main_page, mode):
    page = main_page
    _prepare(page, width=390, height=844, mode=None if mode == "paired" else mode)
    result = page.evaluate("""() => {
      const feed = msg => window.__subtitleDebug.feed(msg);
      const reading = {paragraph_id:'s1'};
      const target = () => document.querySelector('#readingFlow .pair-target')?.textContent || '';
      const partial = (id, text) => feed({type:'partial', preview_id:id, text,
        tentative_text:text, tail_reading:reading, is_stable:false});
      const show = (id, translation) => feed({type:'translation_preview', preview_id:id, translation});
      partial(1, 'The next');
      show(1, '下一位');
      const node = document.querySelector('#readingFlow .reading-pair');
      const values = [target()];
      partial(2, 'The next stop.');
      show(1, 'stale');
      values.push(target());
      show(2, '下一站。');
      values.push(target());
      feed({type:'sentence_committed', sentence_id:'s1', text:'The next stop.', reading,
        tentative_text:'', preview_translation:'下一站。', is_stable:true});
      values.push(target());
      feed({type:'sentence_translation', sentence_id:'s1', translation:'下一站到了。', reading});
      show(2, 'stale');
      values.push(target());
      return [values,node===document.querySelector('#readingFlow .reading-pair'),
        document.querySelectorAll('#readingFlow .reading-pair').length];
    }""")
    assert result[0] == ([""]*5 if mode == "source" else ["下一位", "下一位", "下一站。", "下一站。", "下一站到了。"])
    assert result[1:] == [True, 1]


def test_inexact_preview_bridges_commit_without_changing_history(main_page):
    _prepare(main_page)
    result = main_page.evaluate("""() => {
      const feed = msg => window.__subtitleDebug.feed(msg);
      const reading = {paragraph_id:'s1'};
      const target = () => document.querySelector('#readingFlow .pair-target').textContent;
      feed({type:'partial', text:'The next', tentative_text:'The next', preview_id:4, tail_reading:reading});
      feed({type:'translation_preview', preview_id:4, translation:'下一位'});
      feed({type:'sentence_committed', sentence_id:'s1', text:'The next stop.', reading,
            tentative_text:'', is_stable:true});
      const shown = target();
      feed({type:'partial', text:'Another train', tentative_text:'Another train', preview_id:5,
            tail_reading:{paragraph_id:'s2'}});
      feed({type:'translation_preview', preview_id:5, translation:'另一班车'});
      const history = target();
      feed({type:'sentence_translation', sentence_id:'s1', translation:'下一站。', reading});
      return [shown, history, target()];
    }""")
    assert result == ["下一位", "", "下一站。"]


def test_translation_skips_pending_rows_and_preserves_source_order(main_page):
    page = main_page
    _prepare(page)
    page.evaluate("""() => {
      for (let index = 1; index <= 3; index++) {
        window.__subtitleDebug.feed({type:'sentence_committed',sentence_id:`s${index}`,text:`原文 ${index}。`});
      }
    }""")
    assert page.locator(".reading-pair:has(.pair-target:not(:empty))").count() == 0
    original_height = page.locator("#readingFlow").evaluate("el => el.clientHeight")
    page.evaluate("""() => {
      window.__subtitleDebug.feed({type:'sentence_translation',sentence_id:'s3',translation:'Third translation.'});
      window.__subtitleDebug.feed({type:'sentence_translation',sentence_id:'s1',translation:'First translation.'});
    }""")
    assert page.locator(".reading-pair:has(.pair-target:not(:empty))").evaluate_all("rows => rows.map(el => el.dataset.sid)") == ["s1", "s3"]
    page.evaluate("""() => window.__subtitleDebug.feed({type:'sentence_translation',
      sentence_id:'s2',translation:'Second translation. '.repeat(40)})""")
    _wait_latest(page)
    assert page.locator(".reading-pair:has(.pair-target:not(:empty))").evaluate_all("rows => rows.map(el => el.dataset.sid)") == ["s1", "s2", "s3"]
    assert page.locator("#readingFlow").evaluate("el => el.clientHeight") == original_height
    assert page.locator(".pair-target:empty").count() == 0


def test_target_mode_ignores_source_only_updates(main_page):
    page = main_page
    _prepare(page, mode="target")
    _seed(page)
    result = page.evaluate("""async () => {
      const el = document.getElementById('readingFlow');
      const top = el.scrollTop;
      const nodes = Array.from(el.children);
      let scrolls = 0;
      el.addEventListener('scroll', () => scrolls++);
      for (let index = 1; index <= 30; index++) {
        const text = '最新的原文继续增长。'.repeat(index);
        window.__subtitleDebug.feed({type:'partial',seq:index,text,tentative_text:text,
          stability:{is_stable:false,phase:'generating'}});
        await new Promise(requestAnimationFrame);
      }
      return {top, after:el.scrollTop, scrolls,
        same:nodes.every((node, index) => el.children[index] === node)};
    }""")
    assert result["after"] == pytest.approx(result["top"], abs=1)
    assert result["scrolls"] == 0
    assert result["same"] is True


def test_user_scroll_cancels_queued_and_in_flight_follow(main_page):
    page = main_page
    _prepare(page)
    _seed(page)
    page.evaluate("""() => {
      window.__subtitleDebug.feed({type:'partial',seq:1,text:'增长中的尾句。'.repeat(50),
        tentative_text:'增长中的尾句。'.repeat(50),stability:{is_stable:false,phase:'generating'}});
      const el = document.getElementById('readingFlow');
      el.dispatchEvent(new WheelEvent('wheel', {deltaY:-200}));
      el.scrollTop = 0;
    }""")
    page.evaluate("""async () => { for (let frame = 0; frame < 45; frame++) await new Promise(requestAnimationFrame); }""")
    state = page.evaluate("window.__subtitleDebug.getState()")
    assert state["readingScrollTop"] == 0
    assert state["scrollFollowState"]["reading"]["follow"] is False
    assert state["scrollFollowState"]["reading"]["autoScrolling"] is False


def test_tail_promotion_does_not_jump_to_anchor_the_moving_tail(main_page):
    page = main_page
    _prepare(page)
    _seed(page)
    page.evaluate("""() => {
      const text = '当前尾句会自然换行，并在后端确认后固化为同一段完整内容。'.repeat(15);
      window.__subtitleDebug.feed({type:'partial',seq:1,text,tentative_text:text,
        stability:{is_stable:false,phase:'generating'}});
    }""")
    _wait_latest(page)
    tops = page.evaluate("""() => {
      const el = document.getElementById('readingFlow');
      const tops = [el.scrollTop];
      const text = window.__subtitleDebug.getState().currentTextTail;
      window.__subtitleDebug.feed({type:'sentence_committed',sentence_id:'s19',text});
      tops.push(el.scrollTop);
      window.__subtitleDebug.feed({type:'partial',seq:2,text:'后续内容开始出现。',
        tentative_text:'后续内容开始出现。',stability:{is_stable:false,phase:'generating'}});
      tops.push(el.scrollTop);
      return tops;
    }""")
    assert max(tops) - min(tops) <= 1
    _wait_latest(page)
    assert page.locator("#readingFlow [data-sid='s19']").count() == 1


def test_continuous_growth_scrolls_progressively_without_animation_restarts(main_page):
    page = main_page
    _prepare(page)
    _seed(page)
    samples = page.evaluate("""async () => {
      const el = document.getElementById('readingFlow');
      const samples = [el.scrollTop];
      for (let frame = 0; frame < 45; frame++) {
        if (frame === 0 || frame === 5 || frame === 10) {
          const text = '尾句保持连续增长，不应导致整个阅读区域跳跃。'.repeat(frame + 8);
          window.__subtitleDebug.feed({type:'partial',seq:frame + 1,text,tentative_text:text,
            stability:{is_stable:false,phase:'generating'}});
        }
        await new Promise(requestAnimationFrame);
        samples.push(el.scrollTop);
      }
      return samples;
    }""")
    assert samples[-1] - samples[0] > 100
    steps = [after - before for before, after in zip(samples, samples[1:])]
    assert min(steps) >= -1
    assert max(steps) < (samples[-1] - samples[0]) * 0.5
    assert max(steps) <= page.locator("#readingFlow").evaluate("el => el.clientHeight") * 0.2 + 1
    _wait_latest(page)
    assert page.evaluate("window.__subtitleDebug.getState().scrollFollowState.reading.follow") is True


def test_latest_content_stays_visible_after_resize_and_font_change(main_page):
    page = main_page
    _prepare(page)
    _seed(page)
    page.set_viewport_size({"width": 390, "height": 844})
    _wait_latest(page)
    page.locator("#controlReveal").click()
    page.locator("#subtitleTopFontInput").fill("36")
    page.locator("#subtitleTopFontInput").press("Tab")
    page.locator("#subtitleBottomFontInput").fill("22")
    page.locator("#subtitleBottomFontInput").press("Tab")
    _wait_latest(page)
    assert page.evaluate("window.__subtitleDebug.getState().subtitleTopFontPx") == "36"
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


def _subtitle_frames(page, count=3):
    page.evaluate("async count => { for (let i=0; i<count; i++) await new Promise(requestAnimationFrame); }", count)


def test_reading_follow_lock_accept_touch_on_mobile(main_page, request):
    if request.node.callspec.params["main_page"] != "chromium":
        pytest.skip("Native touch dispatch in Playwright uses Chromium CDP")
    page = main_page
    _prepare(page, width=390, height=844)
    devtools = page.context.new_cdp_session(page)
    devtools.send("Emulation.setTouchEmulationEnabled", {"enabled": True})
    def swipe(selector, dy):
        bounds = page.locator(selector).bounding_box()
        x = round(bounds["x"] + bounds["width"] / 2)
        y = round(bounds["y"] + bounds["height"] / 2)
        devtools.send("Input.dispatchTouchEvent", {
            "type": "touchStart", "touchPoints": [{"x": x, "y": y}],
        })
        for step in (1, 2, 3, 4):
            devtools.send("Input.dispatchTouchEvent", {
                "type": "touchMove", "touchPoints": [{"x": x, "y": y + round(dy * step / 4)}],
            })
            _subtitle_frames(page, 2)
        devtools.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})

    _seed(page, 20)
    lock = page.get_by_role("button", name="始终显示最新")
    lock.click()
    _subtitle_frames(page)
    stack = page.locator("#readingFlow")
    before = stack.evaluate("el => el.scrollTop")
    swipe("#readingFlow", 140)
    _subtitle_frames(page, 6)
    assert stack.evaluate("el => el.scrollTop") == pytest.approx(before, abs=1)
    lock.click()
    _subtitle_frames(page)
    swipe("#readingFlow", 140)
    page.locator("#jumpReading").wait_for(state="visible")


def test_latest_lock_blocks_manual_scroll_and_restores_preference(main_page):
    page = main_page
    _prepare(page, width=390, height=844)
    _seed(page, 20)
    lock = page.get_by_role("button", name="始终显示最新")
    assert lock.get_attribute("aria-pressed") == "false"
    stack = page.locator("#readingFlow")
    stack.hover()
    page.mouse.wheel(0, -320)
    page.wait_for_function("!window.__subtitleDebug.getState().scrollFollowState.reading.follow")
    page.locator("#jumpReading").wait_for(state="visible")
    assert stack.evaluate("el => el.scrollHeight - el.clientHeight - el.scrollTop > 1")

    lock.click()
    assert lock.get_attribute("aria-pressed") == "true"
    assert not page.locator("#jumpReading").is_visible()
    _wait_latest(page)
    before = stack.evaluate("el => el.scrollTop")
    stack.hover()
    page.mouse.wheel(0, -320)
    stack.press("Home")
    stack.press("PageUp")
    _subtitle_frames(page, 6)
    assert stack.evaluate("el => el.scrollTop") == pytest.approx(before, abs=1)
    assert stack.evaluate("el => getComputedStyle(el).overflowY") == "hidden"

    # A focus or scripted scroll can still move an overflow:hidden element.
    stack.evaluate("el => { el.scrollTop = 0; }")
    page.wait_for_function("document.getElementById('readingFlow').scrollTop > 0")
    page.evaluate("""() => {
      window.__subtitleDebug.feed({type:'sentence_committed',sentence_id:'s41',text:'最新原文。'});
      window.__subtitleDebug.feed({type:'sentence_translation',sentence_id:'s41',translation:'Latest translation.'});
    }""")
    _wait_latest(page)
    assert page.locator("#readingFlow [data-sid='s41']").is_visible()

    page.reload()
    assert lock.get_attribute("aria-pressed") == "true"
    _prepare(page, width=390, height=844)
    _seed(page, 20)
    lock.click()
    assert lock.get_attribute("aria-pressed") == "false"
    assert stack.evaluate("el => getComputedStyle(el).overflowY") == "auto"
    stack.evaluate("el => { el.scrollTop -= 320; }")
    page.locator("#jumpReading").wait_for(state="visible")
    page.locator("#jumpReading").click()
    _wait_latest(page)
    page.reload()
    assert lock.get_attribute("aria-pressed") == "false"


def test_reduced_motion_keeps_latest_visible_without_disabling_follow(main_page):
    page = main_page
    page.emulate_media(reduced_motion="reduce")
    _prepare(page)
    _seed(page)
    state = page.evaluate("window.__subtitleDebug.getState()")
    assert state["scrollFollowState"]["reading"]["follow"] is True


def _reading(paragraph, source, translation="", *, ends=False, source_sep="", target_sep=" "):
    return {"paragraph_id": paragraph, "sentence_end": ends,
            "source_text": source, "translation_text": translation,
            "source_separator": source_sep, "translation_separator": target_sep}


def test_obsolete_split_preference_falls_back_without_changing_study_modes(main_page):
    page = main_page
    page.evaluate("""() => {
      localStorage.setItem("voxbridge_reading_zh2en", "split");
      localStorage.setItem("voxbridge_reading_en2zh", "source");
      localStorage.setItem("voxbridge_subtitle_translation_share", "65");
    }""")
    page.reload()
    assert page.locator(".reading-modes button").count() == 3
    assert page.locator("#subtitleStage").get_attribute("data-view") == "paired"
    assert page.evaluate("localStorage.getItem('voxbridge_subtitle_translation_share')") is None
    assert page.evaluate("localStorage.getItem('voxbridge_reading_zh2en')") is None
    page.select_option("#translationDirectionSelect", "en2zh")
    assert page.locator("#subtitleStage").get_attribute("data-view") == "source"


def test_paired_history_survives_rotation_and_font_reflow(main_page):
    page = main_page
    page.emulate_media(reduced_motion="reduce")
    _prepare(page, width=390, height=844)
    _seed(page, 24)
    row = page.locator('.reading-pair[data-sid="s10"]')
    row.evaluate("el => el.scrollIntoView({block:'start'})")
    page.wait_for_function("!window.__subtitleDebug.getState().scrollFollowState.reading.follow")
    for width, height in [(844, 390), (1366, 768), (320, 640)]:
        page.set_viewport_size({"width": width, "height": height})
        _subtitle_frames(page)
        assert row.evaluate("""el => {
          const box = el.getBoundingClientRect();
          const parent = el.parentElement.getBoundingClientRect();
          return box.bottom > parent.top && box.top < parent.bottom;
        }""")
        assert page.locator("#jumpReading").is_visible()
    page.locator("#jumpReading").click()
    _wait_latest(page)


def test_layout_scroll_during_resize_does_not_disable_follow(main_page):
    page = main_page
    page.emulate_media(reduced_motion="reduce")
    _prepare(page, width=1280, height=810)
    page.evaluate("""() => {
      for (let i = 0; i < 100; i++) {
        const id = 't' + i;
        window.__subtitleDebug.feed({type:'sentence_committed', sentence_id:id,
          text:'The original sentence contains a long uninterrupted reference. ' + 'S'.repeat(70)});
        window.__subtitleDebug.feed({type:'sentence_translation', sentence_id:id,
          translation:'这段译文用于在不同的屏幕和字体设置下检查换行及完整显示。'});
      }
    }""")
    for width in [320, 345, 346, 359, 360, 375, 390, 680, 710, 768, 1280]:
        page.set_viewport_size({"width": width, "height": 810})
        _subtitle_frames(page, 4)
        assert page.evaluate("window.__subtitleDebug.getState().scrollFollowState.reading.follow"), width
        assert page.locator("#readingFlow").evaluate("""el => el.scrollWidth <= el.clientWidth &&
          el.scrollHeight - el.clientHeight - el.scrollTop <= 1"""), width


@pytest.mark.parametrize("field", ["subtitleTopFontInput", "subtitleBottomFontInput"])
def test_large_custom_font_switches_to_stacked_pairs(main_page, field):
    page = main_page
    page.locator("#" + field).fill("48")
    _prepare(page, width=1024)
    _seed(page, 1)
    assert page.locator(".pair-source").bounding_box()["y"] > page.locator(".pair-target").bounding_box()["y"] + 20
    page.set_viewport_size({"width": 1920, "height": 1080})
    _subtitle_frames(page)
    assert page.locator(".pair-source").bounding_box()["x"] > page.locator(".pair-target").bounding_box()["x"] + 500


@pytest.mark.parametrize("width", [320, 390, 680, 720, 768, 899, 1024, 1280, 1920, 2560])
def test_paired_reading_layout_and_out_of_order_translations(main_page, width):
    page = main_page
    _prepare(page, width=width, mode=None)
    assert page.locator('[data-mode="paired"]').get_attribute("aria-pressed") == "true"
    assert page.locator("#subtitleSplitter").count() == 0
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")

    def feed(msg):
        page.evaluate("msg => window.__subtitleDebug.feed(msg)", msg)

    for sid, source in [("s1", "A quiet"), ("s2", "morning.")]:
        feed(dict(type="sentence_committed", sentence_id=sid, text=source,
                  reading=_reading("p1", source, source_sep=" ", target_sep="")))
    feed(dict(type="sentence_translation", sentence_id="s2", translation="早晨。"))
    page.evaluate("window.firstPair = document.querySelector('.reading-pair')")
    feed(dict(type="sentence_translation", sentence_id="s1", translation="安静的"))
    feed(dict(type="partial", seq=1, text="Welcome", tentative_text="Welcome",
              tail_reading=_reading("p2", "Welcome")))
    assert page.locator(".latest-translation").get_attribute("data-paragraph-id") == "p1"
    feed(dict(type="sentence_committed", sentence_id="s3", text="Welcome!",
              reading=_reading("p2", "Welcome!"), tentative_text=""))
    feed(dict(type="sentence_translation", sentence_id="s3", translation="欢迎！"))
    _wait_latest(page)
    assert page.locator(".latest-translation").get_attribute("data-paragraph-id") == "p2"
    assert page.evaluate("window.firstPair === document.querySelector('.reading-pair')")
    assert page.locator(".pair-source").all_text_contents() == ["A quiet morning.", "Welcome!"]
    assert page.locator(".pair-target").all_text_contents() == ["安静的早晨。", "欢迎！"]
    target = page.locator(".pair-target").last.bounding_box()
    source = page.locator(".pair-source").last.bounding_box()
    if width >= 720:
        assert source["x"] > target["x"] + target["width"]
        baselines = page.locator(".reading-pair").last.evaluate("""el => [...el.children].map(child => {
          const mark = document.createElement("i");
          mark.style.display = "inline-block";
          child.prepend(mark);
          const y = mark.getBoundingClientRect().y;
          mark.remove();
          return y;
        })""")
        assert baselines[0] == pytest.approx(baselines[1], abs=1)
        assert source["width"] <= 840
    else:
        assert source["y"] >= target["y"] + target["height"]
    assert 0.50 < (source["y"] + source["height"] / 2) / 800 < 0.86


def test_reading_long_revisions_show_latest_without_horizontal_overflow(main_page):
    page = main_page
    page.emulate_media(reduced_motion="reduce")
    page.locator("#subtitleTopFontInput").fill("48")
    page.locator("#subtitleBottomFontInput").fill("38")
    _prepare(page, width=375, height=660, mode=None)
    page.evaluate("""() => {
      window.__subtitleDebug.feed({type:'sentence_committed',sentence_id:'a',text:'All the text. '.repeat(20)});
      window.__subtitleDebug.feed({type:'sentence_translation',sentence_id:'a',translation:'译文内容。'.repeat(30)});
    }""")
    for mode in ["paired", "target", "source", "paired"]:
        page.locator(f'[data-mode="{mode}"]').click()
        _wait_latest(page)
        assert page.locator("#readingFlow").evaluate("""el =>
          el.scrollWidth <= el.clientWidth && el.scrollHeight > el.clientHeight &&
          el.lastElementChild.getBoundingClientRect().bottom <= el.getBoundingClientRect().bottom - 10""")
    assert page.locator(".pair-target").evaluate("el => getComputedStyle(el).fontSize") == "48px"
    assert page.locator(".pair-source").evaluate("el => getComputedStyle(el).fontSize") == "38px"


def test_learning_view_is_direction_specific_and_peek_is_temporary(main_page):
    page = main_page
    page.select_option("#translationDirectionSelect", "en2zh")
    _prepare(page, mode="source")
    page.evaluate("""() => {
      window.__subtitleDebug.feed({type:'sentence_committed',sentence_id:'a',text:'Welcome.'});
      window.__subtitleDebug.feed({type:'sentence_translation',sentence_id:'a',translation:'欢迎。'});
      window.__subtitleDebug.feed({type:'sentence_committed',sentence_id:'b',text:'Next.'});
    }""")
    flow = page.locator("#readingFlow")
    assert "欢迎" not in flow.inner_text()
    hold = page.locator("#compareHold")
    hold.hover()
    page.mouse.down()
    assert "欢迎" in flow.inner_text()
    page.mouse.up()
    assert "欢迎" not in flow.inner_text()
    hold.focus()
    page.keyboard.down("Space")
    assert "欢迎" in flow.inner_text()
    page.evaluate("window.dispatchEvent(new Event('blur'))")
    page.keyboard.up("Space")
    assert "欢迎" not in flow.inner_text()
    page.evaluate("document.getElementById('appCard').classList.remove('controls-hidden')")
    page.select_option("#translationDirectionSelect", "zh2en")
    page.locator('[data-mode="target"]').click()
    assert flow.inner_text().strip() == "欢迎。"
    assert page.locator(".reading-pair").count() == 1
    page.select_option("#translationDirectionSelect", "en2zh")
    assert "Welcome." in flow.inner_text() and "欢迎" not in flow.inner_text()
    page.reload()
    assert page.locator("#subtitleStage").get_attribute("data-view") == "source"
    page.select_option("#translationDirectionSelect", "zh2en")
    assert page.locator("#subtitleStage").get_attribute("data-view") == "target"


def test_paired_history_survives_eviction_and_layout_switch(main_page):
    page = main_page
    page.emulate_media(reduced_motion="reduce")
    _prepare(page, mode="paired")
    _seed(page, 100)
    _wait_latest(page)
    flow = page.locator("#readingFlow")
    flow.click()
    assert page.evaluate("window.__subtitleDebug.getState().scrollFollowState.reading.follow")
    row = page.locator('.reading-pair[data-sid="s42"]')
    row.evaluate("el => el.scrollIntoView({block:'center'})")
    page.wait_for_function("!window.__subtitleDebug.getState().scrollFollowState.reading.follow")
    position = row.bounding_box()["y"]
    page.evaluate("""() => {
      window.__subtitleDebug.feed({type:'sentence_translation',sentence_id:'s3',translation:'Earlier. '.repeat(40)});
      window.__subtitleDebug.feed({type:'sentence_committed',sentence_id:'s101',text:'新句子。'});
    }""")
    assert row.bounding_box()["y"] == pytest.approx(position, abs=1)
    assert page.locator(".reading-pair").count() == 100
    page.locator('[data-mode="source"]').click()
    assert 0 < row.bounding_box()["y"] < 800
    page.locator("#jumpReading").click()
    assert not page.locator("#jumpReading").is_visible()
    assert 0 < page.locator(".reading-pair").last.bounding_box()["y"] < 800
    page.locator("#subtitleFollowLock").click()
    assert flow.evaluate("el => getComputedStyle(el).overflowY") == "hidden"


@pytest.mark.parametrize("size", [(1280, 800), (390, 844)])
@pytest.mark.parametrize("clauses,translations,source_sep,target_sep", [
    (["我们一起来学习这段经文，", "并且思考它带给我们的教导。", "接下来进入新的讨论。"],
     ["We study this passage together,", "and reflect on what it teaches us.", "We now begin a new discussion."], "", " "),
    (["We study this passage together,", "and reflect on what it teaches us.", "We now begin a new discussion."],
     ["我们一起来学习这段经文，", "并且思考它带给我们的教导。", "接下来进入新的讨论。"], " ", ""),
    (["この箇所を一緒に学び、", "私たちへの教えを考えます。", "次の話題に進みます。"],
     ["我们一起来学习这段经文，", "并且思考它带给我们的教导。", "接下来进入新的讨论。"], "", ""),
])
def test_backend_sentence_placement_survives_tail_promotion_and_late_translation(
    main_page, tmp_path, size, clauses, translations, source_sep, target_sep,
):
    page = main_page
    _prepare(page, width=size[0], height=size[1])
    complete = clauses[0] + source_sep + clauses[1] + "\n" + clauses[2]
    page.evaluate("""data => {
      window.__subtitleDebug.feed({type:'partial',seq:1,text:data.text,
        tentative_text:data.text,tail_reading:data.reading,
        stability:{is_stable:false,phase:'generating'}});
    }""", {"text": complete, "reading": _reading("s1", complete, source_sep=source_sep)})
    before = "\n".join(page.locator(".pair-source").all_text_contents())
    first = _reading("s1", clauses[0], source_sep=source_sep, target_sep=target_sep)
    second = _reading("s1", clauses[1], ends=True, source_sep=source_sep, target_sep=target_sep)
    remaining = clauses[1] + "\n" + clauses[2]
    page.evaluate("""data => window.__subtitleDebug.feed({type:'sentence_committed',
      sentence_id:'s1',text:data.text,reading:data.reading,tentative_text:data.tail,
      tail_reading:data.tailReading,is_stable:true})""", {
        "text": clauses[0], "reading": first, "tail": remaining,
        "tailReading": _reading("s1", remaining, source_sep=source_sep),
    })
    assert "\n".join(page.locator(".pair-source").all_text_contents()) == before
    page.evaluate("""data => window.__subtitleDebug.feed({type:'sentence_committed',
      sentence_id:'s2',text:data.text,reading:data.reading,tentative_text:data.tail,
      tail_reading:data.tailReading,is_stable:true})""", {
        "text": clauses[1], "reading": second, "tail": clauses[2],
        "tailReading": _reading("s3", clauses[2], source_sep=source_sep),
    })
    assert "\n".join(page.locator(".pair-source").all_text_contents()) == before
    source_nodes = page.locator(".pair-source").all()
    source_positions = [node.bounding_box() for node in source_nodes]
    page.evaluate("""data => window.__subtitleDebug.feed({type:'sentence_committed',
      sentence_id:'s3',text:data.text,reading:data.reading,tentative_text:'',
      tail_reading:data.tailReading,is_stable:true})""", {
        "text": clauses[2],
        "reading": _reading("s3", clauses[2], ends=True, source_sep=source_sep, target_sep=target_sep),
        "tailReading": _reading("s4", "", source_sep=source_sep),
    })
    assert "\n".join(page.locator(".pair-source").all_text_contents()) == before
    assert page.locator("#readingFlow [data-sid='__tail__']").count() == 0
    after_positions = [node.bounding_box() for node in page.locator(".pair-source").all()]
    assert [p["y"] for p in after_positions] == pytest.approx([p["y"] for p in source_positions], abs=1)
    for index in (2, 0, 1):
        page.evaluate("""data => window.__subtitleDebug.feed({type:'sentence_translation',
          sentence_id:data.sid,translation:data.translation,reading:data.reading})""", {
            "sid": f"s{index + 1}", "translation": translations[index],
            "reading": _reading("s1" if index < 2 else "s3", clauses[index], translations[index],
                                ends=index > 0, source_sep=source_sep, target_sep=target_sep),
        })
    assert "\n".join(page.locator(".pair-target").all_text_contents()) == translations[0] + target_sep + translations[1] + "\n" + translations[2]
    assert "\n".join(page.locator(".pair-source").all_text_contents()) == before
    assert page.locator(".reading-pair").count() == 2
    _wait_latest(page)
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    page.screenshot(path=tmp_path / "reading-flow.png")


def test_reading_metadata_not_punctuation_controls_frontend_paragraphs(main_page):
    page = main_page
    _prepare(page)
    # Deliberately conflicting punctuation proves there is no frontend sentence parser.
    for index, text, paragraph in ((1, "First sentence.", "p1"), (2, "Still same paragraph.", "p1"), (3, "No punctuation", "p2")):
        page.evaluate("""data => window.__subtitleDebug.feed({type:'sentence_committed',
          sentence_id:data.sid,text:data.text,reading:data.reading,tentative_text:'',
          tail_reading:data.reading,is_stable:true})""", {
            "sid": f"s{index}", "text": text,
            "reading": _reading(paragraph, text, source_sep=" "),
        })
    assert "\n".join(page.locator(".pair-source").all_text_contents()) == "First sentence. Still same paragraph.\nNo punctuation"


@pytest.mark.parametrize("lane", ["text", "translation"])
def test_inline_reading_history_keeps_manual_anchor_and_latest_follow(main_page, lane):
    page = main_page
    _prepare(page)
    for index in range(1, 101):
        source = f"第 {index} 段内容保持完整并且继续阐述，"
        target = f"Clause {index} keeps its complete content and continues the discussion,"
        paragraph = f"p{(index - 1) // 3}"
        page.evaluate("""data => {
          window.__subtitleDebug.feed({type:'sentence_committed',sentence_id:data.sid,
            text:data.source,reading:data.reading,tentative_text:'',
            tail_reading:data.reading,is_stable:true});
          window.__subtitleDebug.feed({type:'sentence_translation',sentence_id:data.sid,
            translation:data.target,reading:data.reading});
        }""", {"sid": f"s{index}", "source": source, "target": target,
               "reading": _reading(paragraph, source, target)})
    _wait_latest(page)
    top = page.evaluate("""() => {
      const el = document.getElementById("readingFlow");
      el.dispatchEvent(new WheelEvent('wheel', {deltaY:-200}));
      const content = el.querySelector('[data-paragraph-id="p13"]');
      el.scrollTop += content.getBoundingClientRect().top - el.getBoundingClientRect().top - 12;
      return content.getBoundingClientRect().top;
    }""")
    page.wait_for_function("!window.__subtitleDebug.getState().scrollFollowState.reading.follow")
    page.evaluate("""id => {
      const reading = {paragraph_id:'p0', source_separator:'', translation_separator:' ',
        source_text:'上方历史内容发生合法修订。'.repeat(20),
        translation_text:'An earlier paragraph was legitimately revised. '.repeat(20)};
      window.__subtitleDebug.feed(id === 'text' ?
        {type:'sentence_updated',sentence_id:'s1',text:reading.source_text,reading} :
        {type:'sentence_translation',sentence_id:'s1',translation:reading.translation_text,reading});
      for (let index = 101; index <= 110; index++) {
        reading.paragraph_id = `p${index}`;
        reading.source_text = `新增原文 ${index}。`;
        reading.translation_text = `New translation ${index}.`;
        window.__subtitleDebug.feed({type:'sentence_committed',sentence_id:`s${index}`,
          text:reading.source_text,reading,tentative_text:'',tail_reading:reading,is_stable:true});
        window.__subtitleDebug.feed({type:'sentence_translation',sentence_id:`s${index}`,
          translation:reading.translation_text,reading});
      }
    }""", lane)
    assert page.locator("#readingFlow [data-paragraph-id='p13']").evaluate(
        "el => el.getBoundingClientRect().top",
    ) == pytest.approx(top, abs=1)
    assert page.evaluate("window.__subtitleDebug.getState().historyCount") == 100
    button = page.locator("#jumpReading")
    assert button.is_visible()
    button.click()
    _wait_latest(page)
    assert not button.is_visible()
