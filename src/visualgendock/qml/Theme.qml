import QtQuick

QtObject {
    property bool light: false
    readonly property color canvas: light ? "#eaf2f8" : "#071120"
    readonly property color canvasTop: light ? "#f4f9fc" : "#11243c"
    readonly property color rail: light ? "#dceaf3" : "#081628"
    readonly property color railTop: light ? "#f3f9fd" : "#112a45"
    readonly property color surface: light ? "#fcfeff" : "#102039"
    readonly property color field: light ? "#edf5fa" : "#0a182a"
    readonly property color border: light ? "#c2d6e5" : "#29435c"
    readonly property color text: light ? "#142c43" : "#eff7ff"
    readonly property color secondary: light ? "#476078" : "#a1bbd3"
    readonly property color accent: light ? "#005f8c" : "#82e4f8"
    readonly property color accentInk: light ? "#ffffff" : "#052136"
    readonly property color sapphire: light ? "#3b79b7" : "#438ee5"
    readonly property color selection: light ? "#d8eef8" : "#173b57"
    readonly property color good: light ? "#24654f" : "#8bdec2"
    readonly property color danger: light ? "#aa263a" : "#ffa3ad"
    readonly property color preview: light ? "#e6f0f7" : "#071225"
}
