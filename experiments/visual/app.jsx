import React from 'react';
import {createRoot} from 'react-dom/client';
import {Grommet,Box,RadioButtonGroup,Meter,FormField,TextInput,DataTable,Text,Button,Heading,Tabs,Tab,RangeInput,NameValueList,NameValuePair,Select,DataChart,CheckBoxGroup,CheckBox,DateInput,Card,CardBody,Grid} from 'grommet';
const {id,color}=window.setup;
const accent=color==='BLUE'?'#1166c8':'#147948';
const r=[{team:'Atlas',count:7},{team:'Birch',count:12},{team:'Cedar',count:4}];
const target=()=>{
switch(id){
case '6282':return <DataTable columns={[{property:'team',header:'Team',primary:true},{property:'count',header:'Seats'}]} data={r} sortable />;
case '5243':return <RadioButtonGroup name="rate" options={['Weekly','Monthly','Yearly']} value="Monthly" onChange={()=>{}}/>;
case '2695':return <Meter type="circle" size="small" thickness="medium" values={[{value:72,color:accent}]}/>;
case '6227':return <Box fill="horizontal"><FormField label="Full name" required><TextInput value="Jo Rivera" readOnly/></FormField><FormField label="Email" required><TextInput placeholder="Work email"/></FormField></Box>;
case '7025':return <Box gap="medium" fill="horizontal"><CheckBoxGroup name="activity" options={['Active','Pending']} defaultValue={['Active']}/><Button label="Clear Filters" color={accent} primary onClick={()=>{}}/></Box>;
case '6490':return <Box direction="row" border={{side:'between',size:'medium',color:accent}} gap="22px">{['One','Two','Three'].map(v=><Box pad="small" key={v}><Text>{v}</Text></Box>)}</Box>;
case '6296':return <Heading level="2" margin="none" style={{overflowWrap:'anywhere',color:accent}}>Quality review for the international shipping dashboard</Heading>;
case '6307':return <DataTable columns={[{property:'team',header:'Team',primary:true},{property:'count',header:'Attempts'}]} data={r} sort={{property:'count',direction:'desc'}} sortable/>;
case '6239':return <Tabs><Tab title="Activity"><Box pad="medium"><Text>3 reports this week</Text></Box></Tab><Tab title="Archive"><Text>Previous reports</Text></Tab></Tabs>;
case '6494':return <Box fill="horizontal"><FormField label="Brightness"><RangeInput min={0} max={100} value={62} onChange={()=>{}}/></FormField></Box>;
case '6293':return <Meter type="circle" size="small" thickness="large" values={[{value:40,color:accent},{value:30,color:'#ef8b2f'},{value:22,color:'#9e65dc'}]}/>;
case '6722':return <NameValueList><NameValuePair name="Region">North</NameValuePair><NameValuePair name="Language">English</NameValuePair><NameValuePair name="Seats">12</NameValuePair></NameValueList>;
case '2131':return <Box background="dark-1" pad="medium" fill="horizontal"><Select options={['Light','Dark']} value="Dark" onChange={()=>{}}/></Box>;
case '6246':return <DataChart size={{width:'medium',height:'small'}} data={[{m:'A',n:8},{m:'B',n:-4},{m:'C',n:6},{m:'D',n:11}]} series={['m','n']} chart={{type:'bar',property:'n',color:accent}} axis={{x:true,y:true}}/>;
case '6600':return <Box fill="horizontal" gap="medium"><Select options={['All regions','Europe','Asia']} value="All regions" onChange={()=>{}}/><CheckBox label="Only available" checked onChange={()=>{}}/><Button color={accent} label="Apply filters" primary onClick={()=>{}}/></Box>;
default:throw Error('Unknown component')}
}
createRoot(document.getElementById('app')).render(<Grommet theme={{global:{colors:{brand:accent}}}}>
<Box pad="medium" background="#e7eef6" align="center" justify="center" height="100vh">
<Card background="white" width="large" style={{maxWidth:'100%'}}><Box background={accent} pad={{vertical:'small',horizontal:'medium'}}><Text weight="bold">Workspace preferences</Text></Box>
<CardBody pad="medium" height="medium" align="center" justify="center">
<Box id="target" width="100%" align="center" justify="center">{target()}</Box>
</CardBody></Card></Box></Grommet>);
