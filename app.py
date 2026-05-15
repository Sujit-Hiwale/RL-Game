import streamlit as st
import streamlit.components.v1 as components
import json

st.set_page_config(layout="wide")

st.title("🏁 RL Hill Racing Battle")
st.caption("You vs RL AI • Physics Edition")
with open("model_weights.json","r") as f:

    model_json = f.read()
html = """
<!DOCTYPE html>
<html>
<head>

<style>

body{
    margin:0;
    overflow:hidden;
    background:linear-gradient(#70c5ff,#eaf8ff);
    font-family:Arial;
}

#game{
    display:block;
    margin:auto;
    border:5px solid #111;
    border-radius:20px;
    background:#9fe870;
}

.ui{
    position:absolute;
    top:10px;
    left:50%;
    transform:translateX(-50%);
    width:95%;
    display:flex;
    justify-content:space-between;
    color:white;
    font-size:22px;
    font-weight:bold;
    text-shadow:2px 2px 4px black;
}

.panel{
    background:rgba(0,0,0,0.35);
    padding:12px 20px;
    border-radius:15px;
    min-width:240px;
}

.controls{
    text-align:center;
    margin-top:10px;
}

button{
    padding:14px 34px;
    margin:8px;
    border:none;
    border-radius:15px;
    font-size:20px;
    font-weight:bold;
    cursor:pointer;
    color:white;
    background:#ff7b00;
}

button:hover{
    transform:scale(1.05);
}

</style>
</head>

<body>

<div class="ui">

<div class="panel">
🚗 YOU<br>
Distance: <span id="playerDist">0</span><br>
Coins: <span id="playerCoins">0</span><br>
Score: <span id="playerScore">0</span>
</div>

<div class="panel">
🤖 RL AI<br>
Distance: <span id="aiDist">0</span><br>
Coins: <span id="aiCoins">0</span><br>
Score: <span id="aiScore">0</span>
</div>

</div>

<canvas id="game" width="1400" height="650"></canvas>

<div class="controls">

<button
onmousedown="gas=true"
onmouseup="gas=false">
⛽ GAS
</button>

<button
onmousedown="brake=true"
onmouseup="brake=false">
🛑 BRAKE
</button>

</div>

<script>

const canvas = document.getElementById("game");
const ctx = canvas.getContext("2d");

let gas=false;
let brake=false;

const weights = __MODEL_JSON__;

console.log("RL model loaded");

// ================= TERRAIN =================

const terrainSeed =
    Math.random()*10000;

function hill(x){

    x = x + terrainSeed;

    return 430
        + Math.sin(x*0.008)*90
        + Math.sin(x*0.02)*35
        + Math.sin(x*0.05)*10;
}

// ================= NN HELPERS =================

function relu(x){

    return Math.max(0,x);
}

function linear(input,weight,bias){

    const output=[];

    for(let i=0;i<weight.length;i++){

        let sum=bias[i];

        for(let j=0;j<input.length;j++){

            sum +=
                weight[i][j] * input[j];
        }

        output.push(sum);
    }

    return output;
}

// ================= RL STATE =================

function getState(car){

    const offset =
        car.distance * 10;

    const front =
        hill(offset + 120);

    const current =
        hill(offset);

    const back =
        hill(offset - 120);

    const slopeFront =
        (front-current)/100;

    const slopeBack =
        (current-back)/100;

    return [

        car.speed / 6.5,

        car.rotation,

        car.vy / 10,

        slopeFront,

        slopeBack,

        car.y / 600,

        car.onGround ? 1 : 0,

        car.distance / 5000
    ];
}

// ================= RL PREDICT =================

function predictAction(state){

    if(!weights){

        return 0;
    }

    try{

        const w1 =
            weights[
                "mlp_extractor.policy_net.0.weight"
            ];

        const b1 =
            weights[
                "mlp_extractor.policy_net.0.bias"
            ];

        const w2 =
            weights[
                "mlp_extractor.policy_net.2.weight"
            ];

        const b2 =
            weights[
                "mlp_extractor.policy_net.2.bias"
            ];

        const w3 =
            weights[
                "action_net.weight"
            ];

        const b3 =
            weights[
                "action_net.bias"
            ];

        let h1 =
            linear(state,w1,b1);

        h1 =
            h1.map(relu);

        let h2 =
            linear(h1,w2,b2);

        h2 =
            h2.map(relu);

        const output =
            linear(h2,w3,b3);

        let best=0;

        for(let i=1;i<output.length;i++){

            if(output[i] > output[best]){

                best=i;
            }
        }

        return best;
    }
    catch(err){

        console.log(err);

        return 0;
    }
}

// keyboard
document.addEventListener("keydown",(e)=>{

    if(e.key==="ArrowRight"){
        gas=true;
    }

    if(e.key==="ArrowLeft"){
        brake=true;
    }
});

document.addEventListener("keyup",(e)=>{

    if(e.key==="ArrowRight"){
        gas=false;
    }

    if(e.key==="ArrowLeft"){
        brake=false;
    }
});

// car factory
function createCar(color,yOffset){

    return{

        x:250,
        y:0,

        width:90,
        height:45,

        speed:0,
        rotation:0,

        vy:0,

        distance:0,

        coins:0,
        score:0,

        color:color,
        yOffset:yOffset,

        onGround:false
    };
}

const player=createCar("#ff3b30",-8);
const ai=createCar("#2979ff",55);

const gravity=0.45;

// coins
const coins=[];

for(let i=600;i<50000;i+=350){

    coins.push({

        x:i,
        y:hill(i)-90-Math.random()*40,

        takenPlayer:false,
        takenAI:false
    });
}

// obstacles
const obstacles=[];

for(let i=1200;i<50000;i+=900){

    obstacles.push({

        x:i,
        y:hill(i)-22,

        hitPlayer:false,
        hitAI:false
    });
}

// background
function drawBackground(offset){

    ctx.fillStyle="#8090a8";

    for(let i=0;i<10;i++){

        let x=i*280-(offset*0.2)%280;

        ctx.beginPath();

        ctx.moveTo(x,650);
        ctx.lineTo(x+140,220);
        ctx.lineTo(x+280,650);

        ctx.fill();
    }

    ctx.fillStyle="white";

    for(let i=0;i<6;i++){

        let x=(i*280-(offset*0.35)%1700);

        ctx.beginPath();
        ctx.arc(x,90,30,0,Math.PI*2);
        ctx.arc(x+35,90,40,0,Math.PI*2);
        ctx.arc(x+70,90,30,0,Math.PI*2);
        ctx.fill();
    }
}

// ground
function drawGround(offset){

    ctx.beginPath();

    ctx.moveTo(0,650);

    for(let x=0;x<1400;x++){

        const worldX=x+offset;

        ctx.lineTo(x,hill(worldX));
    }

    ctx.lineTo(1400,650);

    ctx.fillStyle="#58b53f";
    ctx.fill();

    ctx.fillStyle="#7b4b1f";

    ctx.fillRect(0,560,1400,100);
}

// coins
function drawCoins(offset){

    for(let c of coins){

        let sx=c.x-offset;

        if(sx<-50 || sx>1450) continue;

        if(!c.takenPlayer){

            ctx.fillStyle="gold";

            ctx.beginPath();
            ctx.arc(sx,c.y,14,0,Math.PI*2);
            ctx.fill();

            let dx=sx-player.x;
            let dy=c.y-player.y;

            if(Math.sqrt(dx*dx+dy*dy)<40){

                c.takenPlayer=true;

                player.coins++;
                player.score+=15;
            }
        }

        if(!c.takenAI){

            let aiScreenX=
                ai.x+(ai.distance-player.distance)*10;

            let dx=sx-aiScreenX;
            let dy=c.y-ai.y;

            if(Math.sqrt(dx*dx+dy*dy)<40){

                c.takenAI=true;

                ai.coins++;
                ai.score+=15;
            }
        }
    }
}

// rocks
function drawObstacles(offset){

    for(let o of obstacles){

        let sx=o.x-offset;

        if(sx<-100 || sx>1500) continue;

        ctx.fillStyle="#555";

        ctx.beginPath();

        ctx.moveTo(sx-25,o.y+20);
        ctx.lineTo(sx-10,o.y-18);
        ctx.lineTo(sx+18,o.y-22);
        ctx.lineTo(sx+30,o.y+10);

        ctx.fill();

        if(!o.hitPlayer){

            let dx=sx-player.x;
            let dy=o.y-player.y;

            if(Math.sqrt(dx*dx+dy*dy)<50){

                o.hitPlayer=true;

                player.score-=30;

                player.speed*=0.55;

                player.vy=-4;
            }
        }

        if(!o.hitAI){

            let aiScreenX=
                ai.x+(ai.distance-player.distance)*10;

            let dx=sx-aiScreenX;
            let dy=o.y-ai.y;

            if(Math.sqrt(dx*dx+dy*dy)<50){

                o.hitAI=true;

                ai.score-=30;

                ai.speed*=0.55;

                ai.vy=-4;
            }
        }
    }
}

// wheels
function drawWheel(x,y){

    ctx.beginPath();
    ctx.arc(x,y,16,0,Math.PI*2);

    ctx.fillStyle="#111";
    ctx.fill();

    ctx.beginPath();
    ctx.arc(x,y,6,0,Math.PI*2);

    ctx.fillStyle="#999";
    ctx.fill();
}

// car sprite
function drawCar(car){

    ctx.save();

    ctx.translate(car.x,car.y);

    ctx.rotate(car.rotation);

    let bounce=Math.sin(
        Date.now()*0.02*car.speed
    )*2;

    ctx.fillStyle="rgba(0,0,0,0.22)";
    ctx.fillRect(-42,-8+bounce,84,40);

    ctx.fillStyle=car.color;

    ctx.beginPath();

    ctx.moveTo(-40,10);
    ctx.lineTo(-15,-18);
    ctx.lineTo(20,-18);
    ctx.lineTo(42,4);
    ctx.lineTo(38,18);
    ctx.lineTo(-40,18);

    ctx.fill();

    ctx.fillStyle="#ffffff22";

    ctx.fillRect(-18,-15,36,6);

    ctx.fillStyle="#dff6ff";

    ctx.fillRect(-7,-13,21,11);

    drawWheel(-24,22+bounce);
    drawWheel(24,22+bounce);

    ctx.restore();
}

// ================= PHYSICS =================

function updateCar(car,isAI=false){

    // ================= RL AI =================

    if(isAI){

        const state =
            getState(car);

        const action =
            predictAction(state);

        if(action === 1){

            car.speed += 0.045;
        }

        else if(action === 2){

            car.speed -= 0.08;
        }
    }

    // ================= PLAYER =================

    else{

        if(gas){

            car.speed += 0.045;
        }

        if(brake){

            car.speed -= 0.08;
        }
    }

    // friction
    car.speed *= 0.993;

    if(car.speed < 0){
        car.speed = 0;
    }

    if(car.speed > 6.5){
        car.speed = 6.5;
    }

    // move
    car.distance += car.speed;

    const offset =
        car.distance * 10;

    // terrain
    const front =
        hill(offset + 25);

    const back =
        hill(offset - 25);

    const ground =
        hill(offset) + car.yOffset;

    const terrainAngle =
        Math.atan2(front-back,50);

    // gravity
    car.vy += 0.45;

    if(car.onGround){

        car.vy += 0.15;
    }

    car.y += car.vy;

    const wheelY =
        ground - 30;

    // collision
    if(car.y > wheelY){

        if(Math.abs(car.vy) > 2.5){

            car.vy *= -0.22;
        }
        else{

            car.vy = 0;
        }

        car.y = wheelY;

        car.onGround = true;
    }
    else{

        car.onGround = false;
    }

    // slope launch
    const slopeForce =
        (back-front)*0.012;

    if(car.onGround){

        if(
            Math.abs(slopeForce) > 0.7
            && car.speed > 4.2
        ){

            car.vy -=
                Math.abs(slopeForce)*1.8;
        }
    }

    // rotation
    if(car.onGround){

        car.rotation +=
            (terrainAngle-car.rotation)
            * 0.25;
    }
    else{

        car.rotation += 0.015;
    }

    car.score += car.speed * 0.03;
}

// finish line
function drawFinish(offset){

    const finishX=47000-offset;

    if(finishX>-200 && finishX<1600){

        ctx.fillStyle="black";

        ctx.fillRect(finishX,170,16,400);

        ctx.fillStyle="white";

        for(let i=0;i<10;i++){

            ctx.fillRect(
                finishX+16,
                170+i*40,
                42,
                20
            );
        }
    }
}

// game loop
function gameLoop(){

    ctx.clearRect(0,0,1400,650);

    let cameraOffset=
        player.distance*10-250;

    drawBackground(cameraOffset);

    drawGround(cameraOffset);

    drawCoins(cameraOffset);

    drawObstacles(cameraOffset);

    drawFinish(cameraOffset);

    updateCar(player,false);

    updateCar(ai,true);

    // ai screen position
    const aiScreenX=
        ai.x+(ai.distance-player.distance)*10;

    // ai draw
    ctx.save();

    ctx.translate(aiScreenX-ai.x,0);

    drawCar(ai);

    ctx.restore();

    // player draw
    drawCar(player);

    // crown
    ctx.font="40px Arial";

    if(player.distance>ai.distance){

        ctx.fillText(
            "👑",
            player.x-15,
            player.y-75
        );
    }
    else{

        ctx.fillText(
            "👑",
            aiScreenX-15,
            ai.y-75
        );
    }

    // UI update
    document.getElementById("playerDist")
        .innerText=Math.floor(player.distance);

    document.getElementById("playerCoins")
        .innerText=player.coins;

    document.getElementById("playerScore")
        .innerText=Math.floor(player.score);

    document.getElementById("aiDist")
        .innerText=Math.floor(ai.distance);

    document.getElementById("aiCoins")
        .innerText=ai.coins;

    document.getElementById("aiScore")
        .innerText=Math.floor(ai.score);

    // winner
    if(player.distance>4700){

        ctx.fillStyle="rgba(0,0,0,0.6)";
        ctx.fillRect(0,0,1400,650);

        ctx.fillStyle="white";
        ctx.font="70px Arial";

        ctx.fillText("🏆 YOU WIN!",470,320);

        return;
    }

    if(ai.distance>4700){

        ctx.fillStyle="rgba(0,0,0,0.6)";
        ctx.fillRect(0,0,1400,650);

        ctx.fillStyle="white";
        ctx.font="70px Arial";

        ctx.fillText("🤖 RL AI WINS!",410,320);

        return;
    }

    requestAnimationFrame(gameLoop);
}

player.y=hill(0)-30;
ai.y=hill(0)+30;

gameLoop();

</script>

</body>
</html>
"""

html = html.replace(
    "__MODEL_JSON__",
    model_json
)

components.html(html,height=760)