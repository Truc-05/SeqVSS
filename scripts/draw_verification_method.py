"""Render the verification workflow as a vector PDF using PyMuPDF."""

import argparse
from pathlib import Path

import pymupdf


WIDTH, HEIGHT = 1000, 425
INK = "#172129"
PEACH = "#FCF2EA"
BLUE_PANEL = "#EDF5FC"
GREEN_PANEL = "#EEF7EF"
ORANGE = "#A7562E"
BLUE = "#285F8E"
NAVY = "#173E64"
GREEN = "#347251"
PALE_BLUE = "#E8F4FB"
PALE_ORANGE = "#FFF2E5"
WHITE = "#FFFFFF"


def color(hexcode):
    return tuple(int(hexcode[i:i+2], 16) / 255 for i in (1, 3, 5))


def build(output, font_dir):
    with pymupdf.open() as doc:
        page = doc.new_page(width=WIDTH, height=HEIGHT)
        doc.set_metadata({"title": "Overview of the SeqVSS framework"})
        fonts = {
            "Body": "Arial.ttf", "Bold": "Arial Bold.ttf",
            "Title": "Georgia Bold.ttf", "Math": "Arial Italic.ttf",
        }
        metrics = {}
        for name, filename in fonts.items():
            path = str(font_dir / filename)
            page.insert_font(fontname=name, fontfile=path)
            metrics[name] = pymupdf.Font(fontfile=path)

        def rect(x,y,w,h,fill,stroke=None,radius=0,weight=1.25,dashes=None):
            page.draw_rect((x,y,x+w,y+h),fill=color(fill),
                           color=color(stroke) if stroke else None,width=weight,
                           radius=radius/min(w,h) if radius else None,dashes=dashes)

        def line(a,b,ink=INK,weight=1.2):
            page.draw_line(a,b,color=color(ink),width=weight,lineCap=1)

        def dot(x,y,r,fill,stroke=None):
            page.draw_circle((x,y),r,color=color(stroke) if stroke else None,fill=color(fill),width=1.2)

        def text(x,y,label,size=14,font="Body",ink=INK,span=None,center=False):
            width=metrics[font].text_length(label,fontsize=size)
            if span is not None and width>span:
                raise ValueError(f"Text overflows by {width-span:.1f} points: {label}")
            if center:
                x+=(span-width)/2
            page.insert_text((x,y),label,fontname=font,fontsize=size,color=color(ink))

        def arrowhead(a,b,ink):
            dx,dy=b[0]-a[0],b[1]-a[1]
            length=(dx*dx+dy*dy)**.5
            ux,uy=dx/length,dy/length
            head=page.new_shape()
            head.draw_polyline([b,(b[0]-7*ux+3.25*uy,b[1]-7*uy-3.25*ux),
                                  (b[0]-7*ux-3.25*uy,b[1]-7*uy+3.25*ux)])
            head.finish(color=None,fill=color(ink),closePath=True)
            head.commit()

        def arrow(start,*segments,dashed=False,ink=INK,weight=1.8):
            body=page.new_shape()
            current=start
            for first,second,end in segments:
                body.draw_bezier(current,first,second,end)
                current=end
            body.finish(width=weight,color=color(ink),closePath=False,lineCap=1,
                        lineJoin=1,dashes="[5 3] 0" if dashed else None)
            body.commit()
            _,tangent,end=segments[-1]
            arrowhead(tangent,end,ink)

        def panel(x,y,w,h,fill,accent,letter,title,title_size=17.5):
            rect(x,y,w,h,fill,accent,radius=9,weight=1.2)
            rect(x+13,y+17,22,22,WHITE,radius=5)
            text(x+13,y+33,letter,14,"Bold",accent,22,True)
            text(x+43,y+35,title,title_size,"Title",span=w-52)

        def card(x,y,w,h,title,details=(),fill=WHITE,accent=INK):
            rect(x,y,w,h,fill,INK,radius=5)
            text(x+10,y+20,title,15,"Bold",accent,w-20)
            for i,label in enumerate(details):
                text(x+10,y+39+i*17,label,13.5,"Body",span=w-20)

        def formula(x,y,w,parts,size,ink=INK):
            # Draw subscripts as separate vector text spans.
            spans = [(label, size*.69 if sub else size, 3 if sub else 0)
                     for label,sub in parts]
            widths = [metrics["Math"].text_length(label, fontsize=height)
                      for label,height,_ in spans]
            if sum(widths)>w:
                raise ValueError("Formula overflows its box")
            x += (w-sum(widths))/2
            for (label,height,offset),width in zip(spans,widths):
                text(x,y+offset,label,height,"Math",ink)
                x += width

        def robot(x,y,body_color):
            line((x+9,y+2),(x+9,y+6),weight=1)
            dot(x+9,y+1,1.9,WHITE,INK)
            rect(x+1,y+6,16,12,body_color,INK,radius=3,weight=1)
            for dx in (6,12):
                dot(x+dx,y+11,1.35,WHITE)
            line((x+7,y+15),(x+11,y+15),WHITE,weight=.85)

        # Calibration inputs and the two policy families.
        panel(12,12,265,375,PEACH,ORANGE,"1","Policy Optimization")
        card(26,58,237,126,"Paired verdict matrix")
        text(36,98,"Item",12.5,"Bold")
        for index in range(6):
            text(96+25*index,98,f"V{index+1}",12.5,"Bold",BLUE,21,True)
        line((36,103),(248,103),"#D4DDE5")
        example=(
            ("Error 1","ARRRAA"),
            ("Clean 1","ARAARA"),
            ("Error 2","RARRAA"),
        )
        for row,(item,verdicts) in enumerate(example):
            y=108+18*row
            text(36,y+13,item,12.5,"Bold" if row==0 else "Body")
            for index,verdict in enumerate(verdicts):
                x=96+25*index
                observed_example = row==0 and index in (0,2)
                rect(x,y,21,15,PALE_BLUE if verdict=="A" else PALE_ORANGE,
                     BLUE if observed_example else None,radius=2)
                text(x,y+12,verdict,11.5,"Bold",span=21,center=True)
        text(36,175,"Calibration excerpt · A: accept · R: reject",9.25,"Bold",span=217)

        rect(54,194,209,28,WHITE,"#D9B49E",radius=5)
        text(54,213,"Logged call durations",14,"Bold",INK,209,True)
        arrow((40,184),((40,199),(40,221),(40,234)),ink=ORANGE,weight=1.5)
        arrow((144,222),((144,225),(144,229),(144,234)),ink=ORANGE,weight=1.5)
        rect(26,234,237,78,WHITE,ORANGE,radius=6,weight=1.25)
        text(26,252,"Minimize expected time",12.5,"Bold",ORANGE,237,True)
        formula(26,275,237,[("min",0),("π",1),("  E[T",0),("π",1),("]",0)],19)
        formula(26,292,237,[("R",0),("π",1),(" ≥ R",0),("min",1),
                            ("      F",0),("π",1),(" ≤ F",0),("max",1)],17)
        text(26,306,"Catch floor               False-alarm ceiling",10.6,"Body",INK,237,True)

        for y,label,fill,edge,ink in (
            (324,"Static panel allocation (baseline)",WHITE,"#D9B49E",INK),
            (353,"Adaptive verification policy",NAVY,NAVY,WHITE),
        ):
            rect(47,y,216,25,fill,edge,radius=5,weight=1.2)
            text(47,y+17,label,12.8,"Bold",ink,216,True)
        arrow((155,312),((155,316),(155,320),(155,324)),ink=ORANGE,weight=1.5)
        arrow((34,312),((34,323),(34,340),(34,353)),
              ((34,361),(36,365),(47,365)),ink=ORANGE,weight=1.5)

        # Runtime policy. V1 and V3 have returned; V2 is the next example call.
        panel(295,12,415,375,BLUE_PANEL,BLUE,"2","Sequential Verification")
        rect(318,65,369,116,NAVY,NAVY,radius=8,weight=1.2)
        text(318,91,"SeqVSS Controller",23,"Bold",WHITE,369,True)
        text(318,111,"Observed verifier–verdict pairs",13.5,"Body","#E3F0FA",369,True)
        rect(355,120,295,49,"#285577","#7392AC",radius=6,weight=1)
        text(355,136,"Partial verdict set",12,"Bold","#F2F8FD",295,True)
        formula(355,157,295,[("h = {(V",0),("1",1),(", A), (V",0),
                            ("3",1),(", R)}",0)],19,WHITE)

        arrow((263,365),((291,365),(285,310),(285,250)),
              ((285,155),(286,105),(318,105)),ink=BLUE)

        text(312,238,"Six verifier agents",13.5,"Bold",BLUE,130)
        for i in range(6):
            x=314+(i%3)*127
            y=247+(i//3)*51
            selected=i==1
            observed=i in (0,2)
            edge=ORANGE if selected else "#9AB2C3"
            fill=PALE_ORANGE if selected else ("#E4EEF7" if observed else WHITE)
            rect(x,y,116,43,fill,edge,radius=6,weight=1.65 if selected else 1)
            robot(x+14,y+12,ORANGE if selected else BLUE)
            text(x+40,y+27,f"V{i+1}",16,"Bold",span=32)
            if observed:
                verdict="A" if i==0 else "R"
                rect(x+86,y+13,19,18,PALE_BLUE if verdict=="A" else PALE_ORANGE,radius=3)
                text(x+86,y+26,verdict,12,"Bold",span=19,center=True)

        arrow((450,181),((450,209),(474,212),(474,247)),ink=BLUE)
        text(407,212,"Call",15,"Bold",BLUE,40)
        arrow((521,247),((521,216),(555,216),(555,181)),dashed=True,ink=GREEN)
        text(557,210,"Return A or R",13.5,"Bold",GREEN,130)
        text(557,228,"Update the set",12.5,"Body",INK,130)
        text(314,360,"Each verifier is called at most once.",13.5,"Bold",BLUE,377)
        text(314,377,"At most three calls per item.",13.5,"Body",INK,377)

        # Terminal actions in replay and the separate wall-time pilot.
        panel(728,12,260,375,GREEN_PANEL,GREEN,"3","Decision and Evaluation",title_size=16.3)
        for y,label in ((80,"Stop and Accept"),(131,"Stop and Reject")):
            rect(748,y,220,36,WHITE,GREEN,radius=5,weight=1.2)
            text(748,y+23,label,16,"Bold",GREEN,220,True)
            mid=y+18
            arrow((687,mid),((710,mid),(722,mid),(748,mid)),ink=BLUE)
        for mid in (98,149):
            line((968,mid),(977,mid),GREEN,weight=1.4)
        line((977,98),(977,182),GREEN,weight=1.4)
        arrow((977,182),((977,203),(858,182),(858,210)),ink=GREEN,weight=1.5)
        card(748,210,220,68,"Held-out replay",("Catch, false alarms","and logged call time"))
        card(748,300,220,68,"Separate live pilot",("Wall time for fixed-panel","OR short-circuiting"))

        rect(12,395,976,22,"#F5F7FA","#BBC7D0",radius=5,weight=1)
        arrow((31,406),((43,406),(55,406),(66,406)),ink=BLUE,weight=1.4)
        text(77,411,"Call or control flow",12.1,span=164)
        arrow((241,406),((253,406),(265,406),(276,406)),dashed=True,ink=GREEN,weight=1.4)
        text(287,411,"Return verdict and update the set",12.1,span=244)

        doc.subset_fonts()
        doc.save(output,garbage=4,deflate=True)


def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=root/"figures/fig_architecture_method.pdf")
    parser.add_argument("--font-dir",type=Path,default=Path("/System/Library/Fonts/Supplemental"))
    args=parser.parse_args()
    build(args.output,args.font_dir)


if __name__=="__main__":
    main()
